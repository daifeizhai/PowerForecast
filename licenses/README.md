# 第三方模型与运行依赖

冻结权重和状态保持原有字节。发布包仅调整应用清单中的路径。

- Chronos-2 · Apache-2.0 · [官方模型卡](https://huggingface.co/amazon/chronos-2) · [许可证](chronos2-base/LICENSE)
  - `model.safetensors` SHA-256 `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`
- TiRex-2 · Apache-2.0 · [官方模型卡](https://huggingface.co/NX-AI/TiRex-2) · [许可证](tirex2-base/LICENSE)
  - `model.ckpt` SHA-256 `184b160ffbe4c01a26beeba14015ff3507c7497e1f3577114187bbc1d19fcac1`

本包附带冻结权重和许可证。Python 及软件依赖按 README.md 从对应官方来源安装。主要依赖见 `requirements-release.txt`，版本约束见 `python-packages.txt`。
