from tree_sitter import Node

from xoxo.transforms.python.processor import PY_PARSER


def node(code: str) -> Node:
    return PY_PARSER.parse(code.encode()).root_node


def expr(code: str) -> Node:
    return node(code).children[0].children[0]
