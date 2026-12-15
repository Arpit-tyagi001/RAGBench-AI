class RAGError(Exception):
    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidDocumentError(RAGError):
    status_code = 400

class EmptyQueryError(RAGError):
    status_code = 400

class EmbeddingError(RAGError):
    status_code = 500

class LLMError(RAGError):
    status_code = 502
class RetrievalError(RAGError):
    status_code = 500