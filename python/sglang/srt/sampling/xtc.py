import random  
import torch  
from typing import Any, Dict, List, Optional  
from .custom_logit_processor import CustomLogitProcessor  



class XTCLogitProcessor(CustomLogitProcessor):  
    def __call__(  
        self,  
        logits: torch.Tensor,  
        custom_param_list: Optional[List[Dict[str, Any]]] = None,  
    ) -> torch.Tensor:  
        if not custom_param_list:  
            return logits  
              
        for i, params in enumerate(custom_param_list):  
            # 获取XTC参数  
            threshold = params.get("xtc_threshold")  
            probability = params.get("xtc_probability")   
            filter_value = params.get("xtc_filter_value", -float("inf"))  
              
            if threshold is None or probability is None:  
                continue  
                  
            # 按概率决定是否应用XTC  
            if random.random() >= probability:  
                continue  
                  
            # 对当前请求的logits应用XTC算法  
            scores = logits[i]  
            sorted_logits, sorted_indices = torch.sort(scores, descending=True)  
            probs = sorted_logits.softmax(dim=-1)  
              
            # 标记需要移除的token（除了最后一个）  
            sorted_indices_to_remove = torch.full_like(probs, False, dtype=torch.bool)  
            sorted_indices_to_remove[..., :-1] = probs[..., 1:] >= threshold  
              
            # 将排序后的mask映射回原始indices  
            indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)  
            logits[i] = scores.masked_fill(indices_to_remove, filter_value)  
              
        return logits
