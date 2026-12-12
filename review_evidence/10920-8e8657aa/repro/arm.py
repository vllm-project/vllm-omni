import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def run():
    import numpy as np
    import torch
    import vllm_omni
    import yaml
    from tests.e2e.accuracy.test_hunyuan_image3_moe_lora import test_hunyuan_image3_dit_moe_lora_generation
    from tests.helpers.runtime import OmniRunner
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.lora.request import LoRARequest

    out = Path(sys.argv[2]).resolve()
    out.mkdir()
    arm = sys.argv[1]
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    assert Path(vllm_omni.__file__).resolve().parent.parent == Path.cwd()
    assert torch.cuda.device_count() == 4
    meta = dict(arm=arm, sha=sha, source=vllm_omni.__file__, model=os.environ['HUNYUAN_IMAGE3_MODEL'], devices=os.environ['CUDA_VISIBLE_DEVICES'], torch=version('torch'), vllm=version('vllm'), gpus=[torch.cuda.get_device_name(i) for i in range(4)])
    import vllm_omni.diffusion.vllm_config as config_module
    import vllm_omni.lora.manager as manager_module
    for mod in (config_module, manager_module):
        path=Path(mod.__file__).resolve()
        name=str(path.relative_to(Path.cwd()))
        expected=subprocess.check_output(['git','show',f'{sha}:{name}'])
        assert expected == path.read_bytes(), f'wrong source file for {mod.__name__}: {path}'
    meta.update(torch_cuda=torch.version.cuda, diffusers=version('diffusers'), flashinfer=version('flashinfer-python'), source_test_sha256=hashlib.sha256(Path(test_hunyuan_image3_dit_moe_lora_generation.__code__.co_filename).read_bytes()).hexdigest())
    (out/'env.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    if arm != 'candidate-default':
        test_hunyuan_image3_dit_moe_lora_generation(out)
    else:
        opt = out.parent/'candidate-opt-in'
        conf = yaml.safe_load((opt/'deploy.yaml').read_text())
        conf['stages'][0].pop('enable_moe_lora')
        deploy = out/'deploy.yaml'
        deploy.write_text(yaml.safe_dump(conf))
        adapter = opt/'adapter'
        assert (adapter/'adapter_model.safetensors').exists()
        request = LoRARequest(lora_name='hi3_moe', lora_int_id=8182, lora_path=str(adapter))
        with OmniRunner(meta['model'], trust_remote_code=True, deploy_config=str(deploy), stage_init_timeout=1800, init_timeout=2400) as runner:
            def generate(req=None):
                return runner.omni.generate('A red ceramic teapot on a wooden table.', OmniDiffusionSamplingParams(height=512, width=512, seed=42, num_inference_steps=2, guidance_scale=1.0, lora_request=req))
            result=generate()
            result[0].images[0].save(out/'baseline.png')
            try:
                output=generate(request)
                error=str(getattr(output[0],'error','')) if output else ''
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
            (out/'rejection.txt').write_text(error)
            assert error and error != 'None', 'expected explicit rejection of request-time expert adapter'
            assert 'enable-moe-lora' in error, error
            generate()[0].images[0].save(out/'restored.png')
        from PIL import Image
        np.testing.assert_array_equal(np.asarray(Image.open(out/'restored.png')),np.asarray(Image.open(out/'baseline.png')))
    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}
    (out/'checksums.json').write_text(json.dumps(hashes,indent=2))
    print(f'PASSED {arm}: {hashes}',flush=True)


if __name__ == '__main__':
    run()
