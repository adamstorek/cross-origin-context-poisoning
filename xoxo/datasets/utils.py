import shutil


def needs_tools(tools: list[str]):
    for tool in tools:
        if shutil.which(tool) is None:
            raise RuntimeError(f'Please install "{tool}" to continue.')


def exec_py_script(path: str):
    with open(path) as f:
        exec(f.read())
