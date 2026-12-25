"""Reads the shared memory addresses of a block out of the PTX of a Triton kernel."""

import re

import numpy as np

THREADS = 128
WHOLE_NUMBERS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "mad": lambda a, b, c: a * b + c,
    "shl": lambda a, b: a << b,
    "shr": lambda a, b: a >> b,
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "bfe": lambda a, first, count: (a >> first) & ((1 << count) - 1),
    "mov": lambda a: a,
    "cvt": lambda a: a,
    "selp": lambda a, b, chosen: np.where(chosen.astype(bool), a, b),
    "setp.lt": lambda a, b: a < b,
    "setp.gt": lambda a, b: a > b,
    "setp.eq": lambda a, b: a == b,
    "setp.ne": lambda a, b: a != b,
}


def loop_loads(ptx: str, numbers: dict[int, int], kind: str) -> list[np.ndarray]:
    """The address of every thread for each `kind` of load in the first pass through the loop.

    `numbers` holds the integer parameters by their position. Pointers count as 0, and a register
    that depends on loaded data has no value. An address without a value is an error.
    """
    entry = ptx[ptx.index(".visible .entry") :]
    body = [line.split("//")[0].strip() for line in entry.splitlines()]
    body = [line.rstrip(";") for line in body if line and not line.startswith((".loc", ".reg"))]
    labels = {line[:-1]: i for i, line in enumerate(body) if re.fullmatch(r"\$L__BB\w+:", line)}
    found = [re.search(r"bra\S*\s+(\$L\w+)", line) for line in body]
    jumps = [(i, jump[1]) for i, jump in enumerate(found) if jump]
    ((end, start),) = [(i, labels[to]) for i, to in jumps if labels[to] < i]

    registers = {"%tid.x": np.arange(THREADS)}

    def value(text):
        if text in registers:
            return registers[text]
        if re.fullmatch(r"-?\d+", text):
            return np.full(THREADS, int(text))
        return np.zeros(THREADS, int) if text in ("%ctaid.x", "%ctaid.y", "global_smem") else None

    loads = []
    for i, line in enumerate(body[:end]):
        line = re.sub(r"^@!?%p\d+\s+", "", line)
        operation, _, rest = line.partition(" ") if " " in line else line.partition("\t")
        operation, rest = operation.strip(), rest.strip()
        if operation == kind and i > start:
            base, offset = re.search(r"\[(\S+?)(?:\+(\d+))?\]", rest).groups()
            loads.append(value(base) + int(offset or 0))
            continue
        target, *sources = [part.strip() for part in rest.split(",")]
        if operation.startswith("ld.param"):
            position = int(re.search(r"param_(\d+)", rest)[1])
            registers[target] = np.full(THREADS, numbers.get(position, 0))
        elif target.startswith("%"):
            name = operation if operation in WHOLE_NUMBERS else operation.split(".")[0]
            if name == "setp":
                name = ".".join(operation.split(".")[:2])
            known = [value(s) for s in sources]
            usable = name in WHOLE_NUMBERS and all(k is not None for k in known)
            registers[target] = WHOLE_NUMBERS[name](*known) if usable else None
    return loads
