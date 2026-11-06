"""Fase 1: generación de grafos de cómputo etiquetados para el taller.

Convierte modelos de torchvision en grafos de PyTorch Geometric:
  - GAT (nodos): cada operación se etiqueta 0 = guardar, 1 = recomputar.
  - GIN (grafos): cada (modelo, batch, resolución) se etiqueta
    0 = cabe, 1 = cabe solo con rematerialización, 2 = no cabe.
"""
import contextlib
import gc
import io
import math

import torch
import torchvision
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata
from torch_geometric.data import Data

# Tipos de operación (one-hot) y costo relativo de recomputarlas
TIPOS = ["conv", "linear", "norm", "act", "merge", "pool", "other"]
COSTO = {"conv": 1.0, "linear": 1.0, "norm": 0.1, "act": 0.05, "merge": 0.05, "pool": 0.1, "other": 0.1}
CLAVES = [
    ("conv", ["conv"]),
    ("linear", ["linear", "matmul", "addmm"]),
    ("norm", ["norm"]),
    ("act", ["relu", "silu", "gelu", "sigmoid", "swish", "tanh", "dropout", "softmax"]),
    ("merge", ["add", "cat", "mul", "sub"]),
    ("pool", ["pool"]),
]

PRESUPUESTO_GIB = 14.5     # VRAM utilizable de una T4 de Colab (15 GiB nominales)
FRACCION_REMAT = 0.3       # fracción de nodos que se marcan "recomputar"
BYTES_FP32 = 4

# Modelos demasiado grandes para trazar cómodamente en CPU / Colab
EXCLUIR = ["vit_h_14", "vit_l_16", "vit_l_32", "regnet_y_128gf", "regnet_y_32gf", "regnet_y_16gf"]


def tipo_op(nodo, modulos):
    """Clasifica un nodo de torch.fx en uno de TIPOS según su nombre."""
    if nodo.op == "call_module":
        nombre = type(modulos[nodo.target]).__name__.lower()
    else:
        nombre = getattr(nodo.target, "__name__", str(nodo.target)).lower()
    for tipo, claves in CLAVES:
        if any(c in nombre for c in claves):
            return tipo
    return "other"


def bytes_tensor(meta):
    """Bytes de la salida de un nodo (suma si la salida es una tupla de tensores)."""
    if isinstance(meta, TensorMetadata):
        return math.prod(meta.shape) * torch.empty((), dtype=meta.dtype).element_size()
    if isinstance(meta, (tuple, list)):
        return sum(bytes_tensor(m) for m in meta)
    return 0


def trazar(modelo, resolucion=224):
    """Traza el modelo con torch.fx y devuelve una lista de nodos con sus datos (batch = 1)."""
    gm = symbolic_trace(modelo.eval())
    # ShapeProp imprime el traceback antes de relanzar el error; se silencia
    with torch.no_grad(), contextlib.redirect_stderr(io.StringIO()):
        ShapeProp(gm).propagate(torch.randn(1, 3, resolucion, resolucion))
    modulos = dict(gm.named_modules())

    nodos = [n for n in gm.graph.nodes if n.op != "output"]
    indice = {n: i for i, n in enumerate(nodos)}
    info = []
    for i, n in enumerate(nodos):
        usuarios = [indice[u] for u in n.users if u in indice]
        params = sum(p.numel() for p in modulos[n.target].parameters()) if n.op == "call_module" else 0
        info.append({
            "tipo": tipo_op(n, modulos),
            "bytes": bytes_tensor(n.meta.get("tensor_meta")),
            "params": params,
            "usuarios": usuarios,
            "vida": (max(usuarios) - i) if usuarios else 0,  # pasos hasta su último uso
        })
    return info


def features(info, batch=1):
    """Matriz x: one-hot del tipo + log(MB) + log(params) + consumidores + posición.
    El tiempo de vida NO se incluye: la GNN debe inferirlo de sus vecinos (estructura del grafo)."""
    n = len(info)
    filas = []
    for i, d in enumerate(info):
        onehot = [1.0 if d["tipo"] == t else 0.0 for t in TIPOS]
        filas.append(onehot + [
            math.log10(1 + d["bytes"] * batch / 2**20),
            math.log10(1 + d["params"]),
            float(len(d["usuarios"])),
            i / max(n - 1, 1),
        ])
    return torch.tensor(filas, dtype=torch.float)


def aristas(info):
    origen = [i for i, d in enumerate(info) for _ in d["usuarios"]]
    destino = [u for d in info for u in d["usuarios"]]
    return torch.tensor([origen, destino], dtype=torch.long)


def etiquetas_nodos(info):
    """GAT: puntaje = memoria liberada × tiempo de vida / costo de recomputar.
    El top FRACCION_REMAT de nodos con mayor puntaje se marca como 1 (recomputar)."""
    puntaje = torch.tensor([d["bytes"] * d["vida"] / COSTO[d["tipo"]] for d in info], dtype=torch.float)
    k = max(1, int(FRACCION_REMAT * len(info)))
    y = torch.zeros(len(info), dtype=torch.long)
    y[puntaje.topk(k).indices] = 1
    y[puntaje == 0] = 0  # sin memoria o sin reutilización: no tiene sentido recomputar
    return y


def memoria_gb(info, num_params, batch):
    """Estimación de memoria de entrenamiento (GiB) sin y con rematerialización √n."""
    fijo = 4 * num_params * BYTES_FP32  # pesos + gradientes + 2 estados de Adam
    act = [d["bytes"] * batch for d in info]
    sin_remat = fijo + sum(act)
    # Checkpointing √n (Chen et al. 2016): se guarda el último tensor de cada segmento
    # y en el backward solo un segmento a la vez vive completo.
    s = max(1, math.ceil(math.sqrt(len(act))))
    segmentos = [act[i:i + s] for i in range(0, len(act), s)]
    con_remat = fijo + sum(seg[-1] for seg in segmentos) + max(sum(seg) for seg in segmentos)
    return sin_remat / 2**30, con_remat / 2**30


def clase_memoria(sin_remat, con_remat, presupuesto=PRESUPUESTO_GIB):
    if sin_remat <= presupuesto:
        return 0
    return 1 if con_remat <= presupuesto else 2


def nombres_modelos():
    return [m for m in torchvision.models.list_models(module=torchvision.models) if m not in EXCLUIR]


def grafo_gat(nombre="densenet121", resolucion=224, semilla=0, frac_train=0.7):
    """Un grafo con etiquetas por nodo y máscaras train/test (como KarateClub en Lab 5)."""
    info = trazar(torchvision.models.get_model(nombre, weights=None), resolucion)
    data = Data(x=features(info), edge_index=aristas(info), y=etiquetas_nodos(info))
    g = torch.Generator().manual_seed(semilla)
    perm = torch.randperm(data.num_nodes, generator=g)
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.train_mask[perm[:int(frac_train * data.num_nodes)]] = True
    data.test_mask = ~data.train_mask
    data.modelo = nombre
    data.mb = torch.tensor([d["bytes"] / 2**20 for d in info])  # MB de salida por nodo (batch 1)
    return data


def dataset_gin(modelos=None, batches=(1, 8, 32, 64, 128, 256, 512), resoluciones=(128, 224, 320), verbose=True):
    """Lista de grafos (uno por modelo × batch × resolución) con etiqueta de memoria."""
    dataset = []
    for nombre in modelos or nombres_modelos():
        modelo = torchvision.models.get_model(nombre, weights=None)
        num_params = sum(p.numel() for p in modelo.parameters())
        info = []
        for res in resoluciones:
            try:
                info = trazar(modelo, res)
            except Exception as e:  # algunos modelos no se dejan trazar o exigen una resolución fija
                if verbose:
                    print(f"  omitido {nombre} @ {res}: {type(e).__name__}")
                continue
            edge_index = aristas(info)
            for b in batches:
                sin_r, con_r = memoria_gb(info, num_params, b)
                dataset.append(Data(
                    x=features(info, b), edge_index=edge_index,
                    y=torch.tensor([clase_memoria(sin_r, con_r)]),
                    modelo=nombre, batch_size=b, resolucion=res,
                    mem_sin_remat=sin_r, mem_con_remat=con_r,
                ))
        gc.collect()  # libera los grafos de torch.fx (referencias cíclicas) antes del siguiente modelo
        if verbose:
            print(f"{nombre}: {len(info)} nodos, {num_params / 1e6:.1f} M params")
    return dataset


if __name__ == "__main__":
    import time
    from collections import Counter

    # GAT: un grafo grande
    data = grafo_gat("densenet121")
    assert data.edge_index.max() < data.num_nodes and data.x.shape[1] == len(TIPOS) + 4
    print(data)
    print("GAT etiquetas (0=guardar, 1=recomputar):", Counter(data.y.tolist()))

    # GIN: muchos grafos
    t = time.time()
    ds = dataset_gin()
    print(f"\nGIN: {len(ds)} grafos de {len({d.modelo for d in ds})} modelos en {time.time() - t:.0f}s")
    clases = Counter(int(d.y) for d in ds)
    print("GIN etiquetas (0=cabe, 1=solo con remat, 2=no cabe):", clases)
    assert all(d.mem_con_remat <= d.mem_sin_remat for d in ds)
    for d in ds[:3]:
        print(d.modelo, d.batch_size, d.resolucion, f"{d.mem_sin_remat:.2f} GiB / {d.mem_con_remat:.2f} GiB")
