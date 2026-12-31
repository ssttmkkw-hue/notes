"""第二步：排队画。用法：M=模型文件夹 python paint.py
盯着 jobs/z-*.json（一个文件里是一串任务），画到 out/名字.png；画完空等 IDLE 秒（默认 20）就退出。
每个任务：{"name","prompt","w","h","seed","steps":9}，可加 "init" 底稿、"strength" 重画幅度（0 到 1）、"mask":[[x0,y0,x1,y1],…] 只重画这些椭圆（0 到 1 的比例；多写一个 1 就是方框）。"""
import sys,os,json,time,glob,gc,torch,numpy as np
from PIL import Image
from encode import key,E
M=os.environ.get('M','models/zimg').rstrip('/')+'/'; A='./'; kind='z'; os.makedirs('out',exist_ok=True)
torch.set_num_threads(4); torch.set_grad_enabled(False); dt=torch.bfloat16; t0=time.time()
if kind=='z':
    import gguf
    from diffusers import ZImageTransformer2DModel,ZImagePipeline,ZImageImg2ImgPipeline,AutoencoderKL,FlowMatchEulerDiscreteScheduler
    from diffusers.loaders.single_file_utils import convert_z_image_transformer_checkpoint_to_diffusers as conv
    from accelerate import init_empty_weights
    rd=gguf.GGUFReader(M+'z-image-turbo-BF16.gguf'); sd={}
    for t in rd.tensors:
        shp=[int(x) for x in t.shape][::-1]; a=t.data
        if t.tensor_type==gguf.GGMLQuantizationType.BF16: sd[t.name]=torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).reshape(shp)
        else: sd[t.name]=torch.from_numpy(np.array(a)).reshape(shp).to(dt)
    sd=conv(sd); cfg=ZImageTransformer2DModel.load_config(M+'transformer')
    with init_empty_weights(): net=ZImageTransformer2DModel.from_config(cfg)
    miss=net.load_state_dict(sd,strict=False,assign=True); print('missing',miss.missing_keys[:5],'extra',miss.unexpected_keys[:5]); net.eval()
    for n,b in net.named_buffers():
        if b.is_meta: print('meta buffer',n)
    vae=AutoencoderKL.from_pretrained(M+'vae',torch_dtype=torch.float32); sch=lambda:FlowMatchEulerDiscreteScheduler.from_pretrained(M+'scheduler')
print('loaded',round(time.time()-t0),'s',flush=True)
idle=time.time()
while True:
    J=[f for f in sorted(glob.glob(A+f'jobs/{kind}-*.json'))]
    todo=[]
    for f in J:
        for j in json.load(open(f)):
            if not os.path.exists(A+f"out/{j['name']}.png") and not os.path.exists(A+f"out/{j['name']}.png.err") and os.path.exists(E+key(j['prompt'],kind)+'.pt'): todo.append(j)
    if not todo:
        if time.time()-idle>(float(os.environ.get('IDLE','20'))): break
        time.sleep(3); continue
    j=todo[0]; t=time.time(); e=torch.load(E+key(j['prompt'],kind)+'.pt').to(dt); g=torch.Generator().manual_seed(j.get('seed',1)); w,h=j['w'],j['h']
    try:
        if kind=='z':
            a=dict(prompt=None,prompt_embeds=[e],num_inference_steps=j.get('steps',9),guidance_scale=0.,generator=g,output_type='latent')
            if j.get('init'):
                im=Image.open(j['init']).convert('RGB').resize((w,h),Image.LANCZOS); x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].float()/127.5-1; L=(vae.encode(x).latent_dist.mode()-vae.config.shift_factor)*vae.config.scaling_factor; N=torch.randn(L.shape,generator=g)
                p=ZImagePipeline(scheduler=sch(),vae=vae,text_encoder=None,tokenizer=None,transformer=net); st=j.get('strength',.6); n=a['num_inference_steps']; sh=p.scheduler.config.shift; un=lambda v:v/(sh-(sh-1)*v)   # strength = true starting sigma
                a['sigmas']=list(np.linspace(un(st),0,n+1)[:-1]); mk=None
                if j.get('mask'):
                    from PIL import ImageDraw,ImageFilter
                    mm=Image.new('L',(w,h),0); dd=ImageDraw.Draw(mm)
                    for q in j['mask']: (dd.rectangle if len(q)>4 else dd.ellipse)((q[0]*w,q[1]*h,q[2]*w,q[3]*h),fill=255)
                    mm=mm.filter(ImageFilter.GaussianBlur(10)); mk=torch.from_numpy(np.asarray(mm.resize((L.shape[3],L.shape[2]),Image.BILINEAR)).astype('f4')/255)[None,None]
                def cb(pp,i,tt,kw):
                    if mk is not None: s1=float(pp.scheduler.sigmas[i+1]); kw['latents']=(kw['latents'].float()*mk+((1-s1)*L+s1*N)*(1-mk)).to(kw['latents'].dtype)
                    return kw
                z=p(width=w,height=h,latents=((1-st)*L+st*N),callback_on_step_end=cb,**a).images; print('sig',[round(float(v),2) for v in p.scheduler.sigmas],flush=True)
            else: p=ZImagePipeline(scheduler=sch(),vae=vae,text_encoder=None,tokenizer=None,transformer=net); z=p(width=w,height=h,**a).images
            x=vae.decode(z.float()/vae.config.scaling_factor+vae.config.shift_factor).sample[0]; x=((x.permute(1,2,0).clamp(-1,1)+1)*127.5).round().byte().numpy(); y=Image.fromarray(x); im=Image.composite(y,im,mm) if j.get('mask') else y
        im.save(A+f"out/{j['name']}.png"); print(j['name'],w,h,round(time.time()-t),'s',flush=True)
    except Exception as ex:
        import traceback; traceback.print_exc(); open(A+f"out/{j['name']}.png.err",'w').write(str(ex))
    idle=time.time(); gc.collect()
