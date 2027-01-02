# Governance

vLLM-Omni's governance is inspired by the [vLLM governance process](https://docs.vllm.ai/en/latest/governance/process/). We share the same commitment to open source community and meritocratic norms.

## Values

vLLM-Omni aims to be the fastest and easiest-to-use omni-modality inference and serving engine. Our values are aligned with [vLLM's values](https://docs.vllm.ai/en/latest/governance/process/#values):

### Design Values

1. **Top performance**: System performance is our top priority. We monitor overheads, optimize kernels, and publish benchmarks. We never leave performance on the table.
2. **Ease of use**: vLLM-Omni must be simple to install, configure, and operate. We provide clear documentation, fast startup, clean logs, helpful error messages, and monitoring guides. Many users fork our code or study it deeply, so we keep it readable and modular.
3. **Wide coverage**: vLLM-Omni supports frontier models and high-performance accelerators. We make it easy to add new models and hardware. vLLM-Omni + PyTorch form a simple interface that avoids complexity.
4. **Production ready**: vLLM-Omni runs 24/7 in production. It must be easy to operate and monitor for health issues.
5. **Extensibility**: vLLM-Omni serves as fundamental omni-modality infrastructure. Our codebase cannot cover every use case, so we design for easy forking and customization.

### Collaboration Values

1. **Tightly Knit and Fast-Moving**: Our maintainer team is aligned on vision, philosophy, and roadmap. We work closely to unblock each other and move quickly.
2. **Individual Merit**: No one buys their way into governance. Committer status belongs to individuals, not companies. We reward contribution, maintenance, and project stewardship.

## Project Maintainers

### Lead Maintainers

Lead maintainers are responsible for the overall direction and strategy of the project:

- [@Gaohan123](https://github.com/Gaohan123)
- [@hsliuustc0106](https://github.com/hsliuustc0106)
- [@ywang96](https://github.com/ywang96)

### Active Committers

Committers have write access and merge rights. They typically have deep expertise in specific areas of this project and shepherd the community contributions:

- [@alex-jw-brooks](https://github.com/alex-jw-brooks): Frontend, Configuration, and Entrypoint Support
- [@amy-why-3459](https://github.com/amy-why-3459): Omni Modality Model and World Model Support
- [@Bounty-hunter](https://github.com/Bounty-hunter): Diffusion, parallel, and collective communication
- [@david6666666](https://github.com/david6666666): Quantization and Community Relationship
- [@FayeSpica](https://github.com/FayeSpica): Ascend NPU platform, NPU integration, and CI
- [@gcanlin](https://github.com/gcanlin): Hardware plugin and TTS Model Support
- [@haic0](https://github.com/haic0): ROCm / MI300 CI and AMD platform coverage
- [@Isotr0py](https://github.com/Isotr0py): Diffusion and Quantization
- [@linyueqian](https://github.com/linyueqian): TTS and Omni Support
- [@lishunyang12](https://github.com/lishunyang12): Quantization and Configuration
- [@natureofnature](https://github.com/natureofnature): Omni Connector and Duplex Support
- [@NickCao](https://github.com/NickCao): CI, Tests, Entrypoint, and TTS Model Support
- [@princepride](https://github.com/princepride): Diffusion and Omni Support
- [@RuixiangMa](https://github.com/RuixiangMa): Diffusion models, parallel, cache, and docs
- [@SamitHuang](https://github.com/SamitHuang): RL, Diffusion, and cache
- [@Sy0307](https://github.com/Sy0307): TTS Model and AR Engine Support
- [@timzsu](https://github.com/timzsu): Diffusion model integration / LoRA (BAGEL, GR00T), TTS streaming (CosyVoice)
- [@tzhouam](https://github.com/tzhouam): Engine and New Model Support
- [@wtomin](https://github.com/wtomin): Diffusion models, parallel, and docs
- [@wtz2333](https://github.com/wtz2333): World model integration and streaming
- [@wuli666](https://github.com/wuli666): Full-Duplex, TTS/Omni Model Integration, AR Runtime, and Serving
- [@xuechendi](https://github.com/xuechendi): Diffusion and Intel GPU Support
- [@yeahdongcn](https://github.com/yeahdongcn): MUSA backend and model support
- [@ZeldaHuang](https://github.com/ZeldaHuang): Omni Support
- [@ZhengWG](https://github.com/ZhengWG): Omni prefix cache, AR/omni engine core, multimodal serving
- [@ZJY0516](https://github.com/ZJY0516): Diffusion attention backend, kernel fusion, and CustomOp
- [@yuanheng-zhao](https://github.com/yuanheng-zhao): Diffusion cache, offload, and Omni Support

## Reviewer Routing

For path-based reviewer routing, consult [`.github/CODEOWNERS`](https://github.com/vllm-project/vllm-omni/blob/main/.github/CODEOWNERS). Detailed subsystem boundaries and safe-change guidance live in the [module design documents](../design/index.md#module-design-documents).

`CODEOWNERS` is operational routing metadata, not a governance or approval policy. Being listed does not grant committer status or merge rights, and it does not mean every listed reviewer must approve a change. The maintainer roster above is authoritative for project roles and merge rights.

To keep review requests actionable and avoid notification fatigue, `CODEOWNERS` tracks the active on-duty reviewer rotation rather than full historical module authorship: each module path lists at most two active reviewers (with unmatched paths falling back to the lead maintainers via `*`), and assignments are refreshed on a 30-day rolling window based on in-module review activity. On-duty owners are expected to provide initial triage or review feedback on assigned PRs within two business days.

## Committer Nomination Process

Every month, any active committer can nominate new committer(s) to the project. Up to **two new committers** will be admitted per month based on the quality and impact of their contributions.
