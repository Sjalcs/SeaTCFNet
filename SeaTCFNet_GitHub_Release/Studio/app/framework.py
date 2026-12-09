"""Read model exports from the same model/__init__.py used during training."""
import ast
import importlib
import inspect
from pathlib import Path
import sys
import types

def exports(root):
    directory = Path(root).resolve()
    if not (directory / 'model' / '__init__.py').is_file():
        raise ValueError('Select the training framework root containing model/__init__.py')
    tree = ast.parse((directory / 'model' / '__init__.py').read_text(encoding='utf-8-sig'))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('model.'):
            for alias in node.names:
                if alias.name != '*':
                    name = alias.asname or alias.name
                    found[name] = {'module': node.module, 'class': alias.name}
    if not found:
        raise ValueError('No explicit model exports were found in model/__init__.py')
    return found

def constructor(root, definition):
    directory = Path(root).resolve()
    # Avoid eagerly importing every unrelated architecture in the training registry.
    for key in list(sys.modules):
        if key == 'model' or key.startswith('model.'):
            del sys.modules[key]
    package = types.ModuleType('model')
    package.__path__ = [str(directory / 'model')]
    sys.modules['model'] = package
    sys.path.insert(0, str(directory))
    try:
        cls = getattr(importlib.import_module(definition['module']), definition['class'])
        args = {'mode': 'test'} if 'mode' in inspect.signature(cls).parameters else {}
        return cls(**args)
    except ModuleNotFoundError as exc:
        raise ValueError(f'The selected framework model needs dependency: {exc.name}. Install it into the application private Python environment.') from exc
    finally:
        sys.path.remove(str(directory))
