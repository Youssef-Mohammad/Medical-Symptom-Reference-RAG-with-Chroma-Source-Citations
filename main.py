from rag_pipeline import RAGCLI, RAGConfig, RAGPipeline


def main() -> None:
    config = RAGConfig.from_env()
    pipeline = RAGPipeline.from_config(config)
    pipeline.ingest(config.documents_dir)

    cli = RAGCLI(pipeline)
    cli.run()


if __name__ == "__main__":
    main()
