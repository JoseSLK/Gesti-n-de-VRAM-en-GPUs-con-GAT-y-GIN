# Temas mínimos para exponer el taller

Taller: **GNN aplicadas a la planificación de memoria y rematerialización (gestión de VRAM en GPUs)**.
Orden sugerido de estudio: 1 → 2 → 3 → 4 → 5/6 → 7 → 8.

---

## 1. Memoria de la GPU (el problema)

- **VRAM**: memoria propia de la GPU. Si el entrenamiento la excede aparece `CUDA out of memory`.
- **Qué ocupa VRAM al entrenar**:
  - Pesos del modelo.
  - Gradientes (mismo tamaño que los pesos).
  - Estado del optimizador (Adam guarda 2 tensores extra por peso).
  - Activaciones (resultados intermedios de cada capa).
  - Por eso la estimación usa `4 · params` (pesos + gradientes + 2 de Adam).
- **Activaciones**: se guardan en el *forward* porque el *backward* las necesita para calcular gradientes. Suelen ser la mayor parte de la memoria.
- **Forward / backward pass**: el forward calcula la salida; el backward recorre el grafo al revés calculando gradientes.
- **Batch size y resolución**: la memoria de activaciones crece casi linealmente con ambos.
- **Pico de memoria**: el máximo usado en un instante; es lo que decide si el modelo cabe o no.
- **Tiempo de vida (lifetime) de un tensor**: desde que se crea hasta su último uso. Mientras vive, ocupa memoria.

## 2. Rematerialización (la solución)

- **Rematerialización / activation checkpointing**: no guardar algunas activaciones y recalcularlas cuando el backward las pida.
- **Trade-off memoria ↔ cómputo**: se ahorra memoria a cambio de tiempo extra de cálculo.
- **Costo de recomputar**: ReLU, BatchNorm o una suma son baratos; una convolución o capa lineal es cara.
- **Checkpointing √n (Chen et al., 2016)**: guardar solo √n puntos de control; la memoria baja de O(n) a O(√n) con ~1 forward extra.
- **Checkmate (Jain et al., 2020)**: plantea la decisión óptima de qué recomputar como programación entera (ILP). Nosotros usamos una heurística simple inspirada en esa idea; basta saber que el óptimo existe y es costoso de calcular.
- **¿Por qué usar una GNN?** Calcular la decisión óptima es caro; una GNN aprende a aproximarla rápido mirando la estructura del grafo.

## 3. Grafos de cómputo (la representación)

- **DAG (grafo dirigido acíclico)**: nodos = operaciones (conv, relu, add…), aristas = tensores que fluyen de una operación a otra.
- **Orden topológico**: orden en que se ejecutan las operaciones.
- **`torch.fx`**: herramienta de PyTorch que convierte un modelo en su grafo de operaciones (`symbolic_trace`).
- **`ShapeProp`**: recorre ese grafo con una entrada de ejemplo y calcula forma y bytes de cada tensor.
- **Conexiones residuales (ResNet) y concatenaciones (DenseNet)**: hacen que algunos tensores vivan mucho tiempo → la estructura del grafo importa para la memoria.

## 4. GNN básicas (Labs 5 y 6)

- **Grafo en PyTorch Geometric**: `Data(x, edge_index, y)`.
  - `x`: matriz de features de nodos.
  - `edge_index`: aristas en formato COO (2 × num_aristas).
  - `y`: etiquetas.
- **Message passing**: cada nodo actualiza su representación agregando información de sus vecinos.
- **Embedding**: vector aprendido que representa un nodo o un grafo.
- **Transductivo vs. inductivo**: Lab 5 trabaja sobre un solo grafo con máscaras; Lab 6 sobre muchos grafos diferentes.

## 5. GAT — Graph Attention Network (Lab 5, clasificación de nodos)

- **Atención**: la red aprende un peso distinto para cada vecino en vez de promediarlos igual.
- **Multi-head attention**: varias atenciones en paralelo que se combinan.
- **GATv2 vs. GAT**: GATv2 tiene atención "dinámica" (más expresiva). El lab usa `GATv2Conv`.
- **`train_mask` / `test_mask`**: qué nodos se usan para entrenar y cuáles para evaluar.
- **En el taller**: para cada operación del grafo decide **guardar (0)** o **recomputar (1)**.

## 6. GIN — Graph Isomorphism Network (Lab 6, clasificación de grafos)

- **Isomorfismo de grafos y test de Weisfeiler-Lehman (WL)**: GIN es tan potente como el test WL para distinguir grafos.
- **Agregación por suma + MLP**: por eso GIN es más expresivo que agregar con media o máximo.
- **Readout / pooling global** (`global_add_pool`): resume todos los nodos en un vector por grafo. Encaja con el problema: la memoria total también es una suma sobre nodos.
- **Concatenación de capas** (h1, h2, h3): combina información local y global.
- **Mini-batching de grafos** (`DataLoader`, vector `batch`): varios grafos se unen en un gran grafo desconectado.
- **En el taller**: para cada (modelo, batch, resolución) decide **cabe (0)**, **cabe solo con rematerialización (1)** o **no cabe (2)** en una GPU T4 de Colab (14.5 GiB utilizables de 15 GiB nominales).

## 7. Entrenamiento y evaluación

- **Cross-entropy**, **Adam**, learning rate, weight decay, dropout.
- **Desbalance de clases**: hay más nodos "guardar" que "recomputar" → pesos de clase y F1 macro.
- **Métricas**: accuracy, precisión, recall, F1, matriz de confusión.
- **Baseline de clase mayoritaria**: el modelo debe superarlo para que tenga valor.
- **Overfitting**: se detecta comparando curvas de train y validación.
- **Visualización de embeddings** (3D / t-SNE): muestra si las clases quedan separadas.

## 8. Para defender el taller ante la clase

- **Etiquetas heurísticas**: la GNN imita una regla razonable, no la solución óptima. Es una limitación declarada.
- **¿Por qué datos propios y no TpuGraphs?** TpuGraphs es enorme, mide tiempo de ejecución en TPU (no VRAM) y es difícil de explicar en un taller.
- **Fuga de información**: el GIN podría aprender solo del batch size; por eso se reportan resultados por arquitectura.
- **Validación con datos reales**: comparar la memoria estimada con `torch.cuda.max_memory_allocated()` en Colab.

---

## Referencias

- Chen et al. (2016). *Training Deep Nets with Sublinear Memory Cost*. arXiv:1604.06174.
- Jain et al. (2020). *Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization*. arXiv:1910.02653.
- Gusak et al. (2025). *HiRemate: Hierarchical Approach for Efficient Re-materialization of Neural Networks*. ICML 2025.
- Phothilimthana et al. (2023). *TpuGraphs: A Performance Prediction Dataset on Large Tensor Computational Graphs*. arXiv:2308.13490.
- Brody et al. (2022). *How Attentive are Graph Attention Networks?* (GATv2). ICLR 2022.
- Xu et al. (2019). *How Powerful are Graph Neural Networks?* (GIN). ICLR 2019.
