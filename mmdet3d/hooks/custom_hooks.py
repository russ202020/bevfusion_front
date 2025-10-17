from mmcv.runner import HOOKS,Hook
import torch




@HOOKS.register_module()
class MultiPretrainedLoadAndFreezeHook(Hook):
    def __init__(self, pretrained_list, freeze_prefixes=None):
        self.pretrained_list = pretrained_list
        self.freeze_prefixes = freeze_prefixes if freeze_prefixes else []

    def before_run(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model

        # 依次加载每个预训练路径
        for pretrained in self.pretrained_list:
            pth_path = pretrained['pth']
            prefix = pretrained['prefix']

            print(f"[Hook] Loading {prefix} from {pth_path}")
            checkpoint = torch.load(pth_path, map_location='cpu')

            state_dict = checkpoint.get('state_dict', checkpoint)
            filtered_state_dict = {
                k: v
                for k, v in state_dict.items() if k.startswith(prefix)
            }

            submodule = self._get_submodule(model, prefix)
            if submodule is None:
                raise ValueError(f"[Hook] Cannot find submodule with prefix '{prefix}'")

            missing, unexpected = submodule.load_state_dict(filtered_state_dict, strict=False)
            print(f"[Hook] Loaded into '{prefix}' — missing: {missing}, unexpected: {unexpected}")

        # 冷冻指定模块
        for prefix in self.freeze_prefixes:
            submodule = self._get_submodule(model, prefix)
            if submodule is None:
                raise ValueError(f"[Hook] Cannot find submodule with prefix '{prefix}' for freezing")

            for name, param in submodule.named_parameters():
                param.requires_grad = False
            print(f"[Hook] Froze parameters in '{prefix}'")
        

    def _get_submodule(self, model, prefix):
        parts = prefix.split('.')
        mod = model
        try:
            for p in parts:
                mod = getattr(mod, p)
            return mod
        except AttributeError:
            return None


print(HOOKS.module_dict.keys())