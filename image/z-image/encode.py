# 第一步：把提示词读成向量，存进 enc/，然后退出、让出内存。用法：M=模型文件夹 python encode.py jobs.json
import sys,json,os,hashlib,torch
from transformers import AutoTokenizer,Qwen3Model
M=os.environ.get('M','models/zimg'); E='enc/'; os.makedirs(E,exist_ok=True)
key=lambda p,kind='z':kind+hashlib.sha1(p.encode()).hexdigest()[:16]
if __name__=='__main__':
    P=[]
    for f in sys.argv[1:]: P+=[(j['prompt'],j.get('model','z')) for j in json.load(open(f))]
    P=[p for p in dict.fromkeys(P) if not os.path.exists(E+key(*p)+'.pt')]
    if P:
        torch.set_num_threads(4); tk=AutoTokenizer.from_pretrained(M+'/tokenizer'); m=Qwen3Model.from_pretrained(M+'/text_encoder',dtype=torch.bfloat16)
        for p,k in P:
            t=tk.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=True); x=tk(t,return_tensors='pt',truncation=True,max_length=512)
            with torch.inference_mode(): h=m(**x,output_hidden_states=True).hidden_states[-2][0]
            torch.save(h.clone(),E+key(p,k)+'.pt'); print('enc',k,p[:50],tuple(h.shape),flush=True)
