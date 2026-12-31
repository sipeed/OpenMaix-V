"""Projection and state accounting for gated full attention interleaved with Gated DeltaNet."""
def hybrid(c, name, quant, bpw):
    def size(k):
        x=c[k]
        if type(x)!=int or x<=0:raise ValueError(k)
        return x
    n,h,q,kv,hd,vocab=map(size,('num_hidden_layers','hidden_size','num_attention_heads','num_key_value_heads','head_dim','vocab_size'))
    e,k,r,s=map(size,('num_experts','num_experts_per_tok','moe_intermediate_size','shared_expert_intermediate_size'))
    nk,nv,kd,vd=map(size,('linear_num_key_heads','linear_num_value_heads','linear_key_head_dim','linear_value_head_dim'))
    order=c['layer_types']
    if (not isinstance(order,list) or len(order)!=n or set(order)!={'linear_attention','full_attention'}
        or q%kv or nv%nk or k>e or c.get('mlp_only_layers') or c.get('attn_output_gate') is not True
        or c.get('mamba_ssm_dtype')!='float32' or c.get('model_type')!='qwen3_5_moe_text'):
        raise ValueError('unsupported hybrid structure')
    full=order.count('full_attention')
    linear=n-full
    def op(tag,kind,ins,outs,**kw):
        return dict(id=tag,op=kind,out=outs.split(),**{'in':ins.split()},**kw)
    def proj(tag,x,y,m,d,count=1,total=1):
        params=m*d*count
        if int(params*bpw)!=params*bpw:raise ValueError('fractional packed byte')
        return op(tag,'linear' if total==1 else 'moe_linear',x,y,m=m,k=d,
                  active=count,resident=total,params=params,w_bytes=int(params*bpw))
    def layer(attention):
        return [op('norm1','rmsnorm','h_in','x1')]+attention+[
            op('res1','add','h_in o','h_mid'),op('norm2','rmsnorm','h_mid','x2'),
            proj('gate','x2','scores',e,h),op('router','moe_gate_topk','scores','ids mix',experts=e,top_k=k),
            proj('routed_up','x2 ids','g u',2*r,h,k,e),op('act','swiglu','g u','a'),
            proj('routed_down','a ids','rows',h,r,k,e),op('reduce','weighted_sum','rows mix','routed'),
            proj('shared_gate','x2','sg',1,h),proj('shared_up','x2','g2 u2',2*s,h),
            op('act2','swiglu','g2 u2','a2'),proj('shared_down','a2','shared',h,s),
            op('scale','sigmoid_mul','sg shared','scaled'),op('mix','add','scaled routed','ffn'),
            op('res2','add','h_mid ffn','h_out')]
    types={'full_attention':layer([
        proj('q_gate','x1','q gate',2*q*hd,h),proj('k','x1','k',kv*hd,h),proj('v','x1','v',kv*hd,h),
        op('rotate','qk_norm_rope','q k','qr kr',partial=c['rope_parameters']['partial_rotary_factor']),
        op('attend','gqa_attention','qr kr v kv_in','ctx kv_out'),
        op('gated','sigmoid_mul','gate ctx','gated'),proj('out','gated','o',h,q*hd)]),
        'linear_attention':layer([
        proj('qkv','x1','qkv',2*nk*kd+nv*vd,h),proj('z','x1','z',nv*vd,h),
        proj('alpha','x1','alpha',nv,h),proj('beta','x1','beta',nv,h),
        op('conv','causal_conv_silu','qkv conv_in','q k v conv_out',width=size('linear_conv_kernel_dim')),
        op('state','gated_delta','q k v alpha beta state_in','ctx state_out',shape=[nv,kd,vd]),
        op('gated','gated_rmsnorm','ctx z','gated'),proj('out','gated','o',h,nv*vd)])}
    counts={t:sum(x.get('params',0) for x in ops) for t,ops in types.items()}
    body=sum(counts[t] for t in order)
    head=vocab*h
    return dict(schema='openmaix.hybrid_projection_ir.v1',name=name,layers=n,hidden_size=h,
                intermediate_size=r,q_heads=q,kv_heads=kv,head_dim=hd,vocab_size=vocab,
                rope_theta=c['rope_parameters']['rope_theta'],quant=quant,
                layer_types=order,layer_ops_by_type=types,layer_ops=types[order[0]],layer_ops_scope='first_layer_only',
                active_params_by_type=counts,full_attention_layers=full,
                state_rw_bytes=2*linear*nv*kd*vd*4,lm_head_params=head,lm_head_weight_bytes=int(head*bpw),
                token_active_params=body+head,token_active_weight_bytes=int((body+head)*bpw),
                prefill_gemm_flops_per_token=2*body,expert_count=e,top_k=k,
                extra_expert_bytes_all_layers=int(n*3*h*r*bpw),
                scope='Projection accounting only. Excludes convolution, recurrent arithmetic, norms, MTP and vision.')
