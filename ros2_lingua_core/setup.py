from setuptools import find_packages, setup

setup(
    name="ros2_lingua_core",
    version="0.2.0",
    packages=find_packages(),
    package_data={"ros2_lingua_core.eval": ["cases.yaml"]},
    install_requires=["setuptools"],
    tests_require=["pytest"],
    extras_require={
        "openai": ["openai"],
        "anthropic": ["anthropic"],
        "ollama": ["ollama"],
        "all": ["openai", "anthropic", "ollama"],
        # python -m ros2_lingua_core.eval (the grounding evaluation)
        "eval": ["pyyaml"],
        "dev": [
            "pyyaml",
            "pytest>=7.0,<8.1.0",
            "pytest-cov>=4.0",
            "pytest-timeout>=2.0",
        ],
    },
    zip_safe=True,
)
