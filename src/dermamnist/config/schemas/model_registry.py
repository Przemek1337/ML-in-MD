from dermamnist.config.schemas.strict_model import StrictModel


class ModelRegistry(StrictModel):
    heads: dict[str, str]
