import json
import subprocess
import sys
from pathlib import Path
import torch
from tests.diffusion.diffusion_kv.test_initialization import _od_config
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.quantization import build_quant_config

def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    rows=[]
    for label, opt, path, backend, is_moe, kernel, quant in [
        ('BF16 base',False,None,'peft',True,'auto',None),
        ('BF16 opt-in',True,None,'peft',True,'auto',None),
        ('startup PEFT',False,'/adapter','peft',True,'auto',None),
        ('distill',True,'/adapter','distill',True,'auto',None),
        ('dense',True,None,'peft',False,'auto',None),
        ('online FP8 base',False,None,'peft',True,'auto',{'method':'online','moe':'fp8_per_tensor_dynamic'}),
        ('online MXFP4 Marlin base',False,None,'peft',True,'marlin',{'method':'online','moe':'mxfp4'}),
    ]:
        od=_od_config(diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY, is_moe=is_moe, enable_moe_lora=opt, lora_path=path, lora_backend=backend, moe_backend=kernel, quantization_config=build_quant_config(quant) if quant else None)
        config=create_diffusion_vllm_config(torch.device('cpu'),od)
        rows.append(dict(case=label,LoRAConfig=config.lora_config is not None,requested_backend=kernel))
    Path(sys.argv[1]).write_text(json.dumps(dict(sha=sha,device='cpu',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
