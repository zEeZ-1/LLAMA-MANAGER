"""Launch the frozen v4 controller."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--mode',choices=('rolling','window'),default='rolling')
parser.add_argument('--lookahead',type=int,default=4,choices=range(1,9))
parser.add_argument('--slots',type=int,default=7,choices=range(2,9))
parser.add_argument('--ready',type=int,default=2)
parser.add_argument('--profile',type=Path,default=here/'profiles/default.profile')
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--release-version','--version',action='version',version='myllama_v4 (2026-11-28 unified-prefill)')
opt,extra=parser.parse_known_args()
tag,c,w,ctx,b=opt.profile.read_text().splitlines()[0].split()
if tag!='rolling-v1' or not 1<=opt.ready<=opt.slots<=int(w):
    parser.error('require 1 <= ready <= slots <= profile window')
release=here
env={k:v for k,v in os.environ.items() if not k.startswith(('MYLLAMA_ROLL_','MYLLAMA_V4_','MYLLAMA_UNIFIED_'))}
for k in ('MYLLAMA_PREFILL_GENERAL','GGML_PIPELINE_SERIAL'):
    env.pop(k,None)
env.update(MYLLAMA_MTP='0',MOE_MMQ_IQ3_GATE_J='32',MYLLAMA_ROLL_PROFILE=str(opt.profile.resolve()),
           MYLLAMA_ROLL_H=str(opt.lookahead),MYLLAMA_ROLL_Q=str(opt.ready),MYLLAMA_UNIFIED_MODE=opt.mode,
           MYLLAMA_UNIFIED_P=str(opt.slots),GGML_RPC_BUFFER_MAX_MIB='512')
args=shlex.split(subprocess.check_output([str(release/'serve-base.sh'),'--dry-run'],text=True,env=env))
args+=['--ctx-size',ctx,'--batch-size',b,'--ubatch-size',c,'--rpc-prefill-window',w,*extra]
env['LD_LIBRARY_PATH']=f"{here/'controller'}:{release/'bin'}:{env.get('MYLLAMA_CUDA_LIB_DIR','/usr/local/cuda-13.2/lib64')}"
env['LD_PRELOAD']=':'.join(str(release/'kernels'/k) for k in ('moe-mmq-tiles.so','overlay-hybrid.so','l2-hint.so','mmq-fused.so'))
if opt.dry_run:
    print(shlex.join(args))
    raise SystemExit(0)
os.execve(args[0],args,env)
