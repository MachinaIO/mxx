"""Compare the checked-in PTX of `mxx_tfhe_key_switch` with the IR function `KeySwitch`.

This is a test, not a proof: the PTX equivalence theorem is still open. Needs an NVIDIA GPU and
`lake build`. `ALGOIR_GPU_CASES` sets the number of random small cases, and
`ALGOIR_GPU_FULL=1` adds the size of the TFHE library parameters (N = 1024, n = 630).
"""

import ctypes
import os
import random
import struct
import unittest
from pathlib import Path

from test_algoir import evaluate

PTX = Path(__file__).resolve().parents[2] / "lattice-ir/cuda/ptx/lattice_ir_abi_v1.ptx"


class Gpu:
    """One kernel of the PTX file, launched through the CUDA driver with ABI v1 arguments."""

    def __init__(self, symbol: str):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        device, context, module = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
        self.function = ctypes.c_void_p()
        self.call("cuInit", 0)
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        self.call("cuCtxCreate_v2", ctypes.byref(context), 0, device)
        self.call("cuModuleLoadData", ctypes.byref(module), PTX.read_bytes() + b"\0")
        self.call("cuModuleGetFunction", ctypes.byref(self.function), module, symbol.encode())

    def call(self, name: str, *args):
        code = getattr(self.cuda, name)(*args)
        if code != 0:
            raise RuntimeError(f"{name} failed with CUDA error {code}")

    def upload(self, data: bytes) -> int:
        pointer = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(pointer), ctypes.c_size_t(max(len(data), 8)))
        if data:
            self.call("cuMemcpyHtoD_v2", pointer, data, ctypes.c_size_t(len(data)))
        self.buffers.append(pointer)
        return pointer.value

    def words(self, xs: list[int]) -> bytes:
        return struct.pack(f"<{len(xs)}I", *xs)

    def run(self, params: list[int], inputs: list[list[int]], output: int, blocks: int,
            shared: int) -> list[int]:
        self.buffers = []
        views = [(self.upload(self.words(x)), 4 * len(x)) for x in inputs]
        out = self.upload(b"\xff" * 4 * output)
        table = lambda vs: self.upload(b"".join(struct.pack("<QQ", *v) for v in vs))
        status = self.upload(b"\0" * 8)
        args = [ctypes.c_uint64(p) for p in (
            self.upload(struct.pack(f"<{len(params)}Q", *params)), table(views),
            table([(out, 4 * output)]), 0, 0, status)]
        pointers = (ctypes.c_void_p * 6)(*(ctypes.addressof(a) for a in args))
        self.call("cuLaunchKernel", self.function, blocks, 1, 1, 256, 1, 1, shared, None,
                  pointers, None)
        self.call("cuCtxSynchronize")
        result = ctypes.create_string_buffer(4 * output)
        self.call("cuMemcpyDtoH_v2", result, ctypes.c_uint64(out), ctypes.c_size_t(4 * output))
        for b in self.buffers:
            self.call("cuMemFree_v2", b)
        return list(struct.unpack(f"<{output}I", result.raw))


def word() -> int:
    """A uniform word, or often one at a rounding or wrapping boundary."""
    near = random.choice([0, 1 << 15, 1 << 16, 1 << 31, 1 << 32]) + random.randint(-2, 2)
    return random.choice([random.getrandbits(32), near % (1 << 32)])


class GpuKeySwitch(unittest.TestCase):
    def compare(self, gpu: Gpu, N: int, n: int, bits: int, digits: int):
        c = [word() for _ in range(N + 1)]
        A = [[[word() for _ in range(n)] for _ in range(digits)] for _ in range(N)]
        b = [[word() for _ in range(digits)] for _ in range(N)]
        D = 1 << (32 - bits * digits)
        meaning = evaluate("KeySwitch", "KeySwitch", [N, n, 1 << bits, digits, D, 1 << 32, c, A, b])
        self.assertIsNotNone(meaning)
        ptx = gpu.run([N, n, bits, digits], [c, [x for rows in A for row in rows for x in row], sum(b, [])],
                      n + 1, n // 256 + 1, (N * digits + 7) // 8 * 8)
        a, body = meaning["pair"]
        self.assertEqual(ptx, a + [body], (N, n, bits, digits))

    def test_gpu_key_switch_matches_ir(self):
        gpu = Gpu("mxx_tfhe_key_switch")
        for _ in range(int(os.environ.get("ALGOIR_GPU_CASES", "20"))):
            digits = random.randint(1, 8)
            # The kernel stores digits in bytes and unrolls at most eight of them.
            bits = random.randint(1, min(8, 32 // digits))
            self.compare(gpu, random.randint(1, 24), random.randint(1, 300), bits, digits)
        if os.environ.get("ALGOIR_GPU_FULL") == "1":
            self.compare(gpu, 1024, 630, 2, 8)


if __name__ == "__main__":
    unittest.main()
