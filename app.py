from rag_pipeline.ui import StreamlitRAGApp


def main() -> None:
    app = StreamlitRAGApp()
    app.run()


if __name__ == "__main__":
    main()
