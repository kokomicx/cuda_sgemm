from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="my_sgemm",
    version="0.1",
    include_dirs=["include"], # 指定头文件路径
    ext_modules=[
        CUDAExtension(
            "my_sgemm",
            ["kernel/sgemm_ops.cpp", "kernel/sgemm_kernel.cu"],
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    }
)