flowchart TD
    A[planner] --> B[plan_specer]
    B --> C[writer]

    C -->|reviewer_mode = false| F[finalize_slides]

    C -->|reviewer_mode = true| D[reviewer]

    D -->|retry| E[increment]
    D -->|end| F

    E --> G[writer_refiner]

    G -->|review| D
    G -->|finalize| F

    F --> H([END])