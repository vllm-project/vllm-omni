"""Record successful Ascend FULL graph replays in an untimed diagnostic only."""
import importlib.machinery
import os
import sys

OUTPUT = os.environ.get("AR_REVIEW_REPLAY_EVENTS")

class ReplayFinder:
    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname not in ("vllm_ascend.worker.v2.aclgraph_utils", "torch_npu.npu.graphs"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        loader = spec.loader
        execute = loader.exec_module
        def load(module):
            execute(module)
            if fullname == "torch_npu.npu.graphs":
                original = module.NPUGraph.replay
                def driver_replay(self):
                    result = original(self)
                    if os.path.isfile(os.path.join(OUTPUT, "active")):
                        with open(os.path.join(OUTPUT, str(os.getpid()) + ".driver"), "a") as out:
                            print("replay", file=out)
                    return result
                module.NPUGraph.replay = driver_replay
                return
            run = module.ModelAclGraphManager.run_fullgraph
            def measured(self, desc):
                result = run(self, desc)
                if os.path.isfile(os.path.join(OUTPUT, "active")):
                    with open(os.path.join(OUTPUT, str(os.getpid()) + ".tsv"), "a") as out:
                        print(self.model_runner.device, desc.num_reqs, desc.num_tokens, sep="\t", file=out)
                return result
            module.ModelAclGraphManager.run_fullgraph = measured
        loader.exec_module = load
        return spec

if OUTPUT:
    sys.meta_path.insert(0, ReplayFinder())
