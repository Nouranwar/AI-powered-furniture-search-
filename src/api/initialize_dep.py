from functools import wraps

from dependencies import dependencies


def inject_dependencies(func):
    @wraps(func)
    def wrapper(*args, **kwargs):

        if dependencies.model is None:
            return {"message": "SigLIP model is not initialized"}, 500

        if dependencies.crud is None:
            return {"message": "CRUD is not initialized"}, 500

        if dependencies.qdrant_repo is None:
            return {"message": "Qdrant repository is not initialized"}, 500

        return func(
            model=dependencies.model,
            crud=dependencies.crud,
            qdrant_repo=dependencies.qdrant_repo,
            *args,
            **kwargs
        )

    return wrapper