flowchart TD
    A[load_lecture] --> B[aggregate_media]

    B --> C[distribute_images]
    B --> D[distribute_tables]

    C --> E([END])
    D --> E