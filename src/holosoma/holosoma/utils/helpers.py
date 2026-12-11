from __future__ import annotations

import importlib
from typing import Any, cast


def get_class(path: str) -> type[Any]:
    """Dynamically import and return a class from a module path.

    This is a replacement for hydra.utils.get_class that doesn't require Hydra.

    Parameters
    ----------
    path : str
        The fully qualified path to the class (e.g., "holosoma.envs.MyEnv")

    Returns
    -------
    Type[Any]
        The imported class

    Examples
    --------
    >>> MyClass = get_class("holosoma.envs.MyEnv")
    >>> instance = MyClass(config)
    """
    module_path, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return cast("type[Any]", getattr(module, class_name))


def instantiate(config: Any, **kwargs: Any) -> Any:
    """Instantiate an object from a config with a _target_ field.

    This is a replacement for hydra.utils.instantiate that doesn't require Hydra.
    It expects the config to have a _target_ attribute specifying the class path,
    and uses any other attributes as constructor arguments, merged with kwargs.

    Parameters
    ----------
    config : Any
        Configuration object with _target_ field and optional constructor args
    **kwargs : Any
        Additional keyword arguments to pass to the constructor (override config)

    Returns
    -------
    Any
        Instantiated object

    Examples
    --------
    >>> config = OptimizerConfig(_target_="torch.optim.AdamW", weight_decay=0.001)
    >>> optimizer = instantiate(config, params=model.parameters(), lr=0.001)
    """
    if not hasattr(config, "_target_"):
        raise ValueError(f"Config must have a '_target_' attribute, got: {config}")

    target_class = get_class(config._target_)

    # Extract all config attributes except _target_
    config_dict = {}
    if hasattr(config, "__dict__"):
        config_dict = {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
    elif hasattr(config, "__dataclass_fields__"):
        # For dataclasses
        import dataclasses

        config_dict = {
            field.name: getattr(config, field.name)
            for field in dataclasses.fields(config)
            if not field.name.startswith("_")
        }

    # Merge config args with kwargs (kwargs take precedence)
    merged_kwargs = {**config_dict, **kwargs}

    return target_class(**merged_kwargs)
