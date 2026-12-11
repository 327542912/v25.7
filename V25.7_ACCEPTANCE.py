# -*- coding: utf-8 -*-
"""XiangCore V25.7 device-side acceptance checks. Mechanics tests, not proof of semantic/causal validity."""
import argparse, importlib.util, json, math, os, pickle, random, statistics, sys, tempfile, time, traceback
from pathlib import Path


def load_core(path):
    spec = importlib.util.spec_from_file_location("xiangcore_v257_under_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="V25.7 主源码路径；默认使用本脚本同目录")
    ap.add_argument("--stress-items", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--output", default="V25.7_ACCEPTANCE_RESULTS.json")
    args = ap.parse_args()
    random.seed(args.seed)
    import numpy as np
    import torch
    source = Path(args.source) if args.source else Path(__file__).resolve().with_name("run_v25_7_single.py")
    if not source.is_file():
        print(json.dumps({"fatal": f"找不到主源码：{source}", "hint": "将本脚本与 run_v25_7_single.py 放在同一目录，或使用 --source 指定路径。"}, ensure_ascii=False, indent=2))
        return 2
    core = load_core(source)
    report = {"version":"V25.7", "source":str(source), "seed":args.seed, "checks":{}, "limitations":[]}

    def check(name, fn):
        t0=time.perf_counter()
        try:
            detail=fn()
            report["checks"][name]={"status":"pass", "seconds":round(time.perf_counter()-t0,4), "detail":detail}
        except Exception as e:
            report["checks"][name]={"status":"fail", "seconds":round(time.perf_counter()-t0,4), "error":repr(e), "traceback":traceback.format_exc(limit=5)}

    def multilingual():
        cases=[("中文设备温度升高",0), ("学而时习之，不亦说乎",1), ("The machine temperature is rising.",2), ("これは日本語の動作確認です。",3)]
        rows=[]
        for text, expected in cases:
            got=core.detect_language(text)
            tags=core.text_to_three_tags(text)
            assert got==expected, (text, expected, got)
            assert len(tags[0])==len(text) and len(tags[1])==len(text), (text, len(tags[0]), len(tags[1]))
            rows.append({"text":text,"expected_route":expected,"actual_route":got,"tag_lengths":[len(tags[0]),len(tags[1])]})
        return {"cases":rows,"scope":"script/language routing and tag alignment only; not full grammar accuracy"}
    check("trilingual_script_routing", multilingual)

    def stage_evolution():
        mem=core.UnifiedCognitiveMemory(24, concept_threshold=0.99)
        samples=[
            ("zh-positive","设备温度升高导致性能下降",[1.0]+[0.01]*23),
            ("en-negative","Performance does not decline because of higher temperature",[0.01,1.0]+[0.01]*22),
            ("ja-positive","高温のため性能が低下する",[0.01,0.01,1.0]+[0.01]*21),
        ]
        ids=[]
        for eid,text,vec in samples:
            r=mem.observe(text=text, vector=torch.tensor(vec), user_id="accept-user", session_id="accept-session", source="acceptance", object_id="same-machine", evidence_id=eid, confidence=.7, reliability=.8, rationale="验收样本：保留新旧证据，不预设哪条为真")
            ids.append(r["evidence_id"])
        ledger=mem.objects[("user:accept-user","same-machine")]
        assert len(ledger)==3, len(ledger)
        assert len({x["stage_id"] for x in ledger})==3
        assert all(e in mem.evidence for e in ids)
        assert any(mem.evidence[e]["conflicts_with"] for e in ids), "预期检测到正反证据冲突"
        dup=mem.observe(text=samples[0][1], vector=torch.tensor(samples[0][2]), user_id="accept-user", session_id="accept-session", source="acceptance", object_id="same-machine", evidence_id=ids[0])
        assert dup.get("duplicate") is True and len(ledger)==3
        edges=[x for x in mem.causal_edges.values() if x["source_evidence_id"] in ids]
        assert len(edges)>=2, len(edges)
        _, hits=mem.retrieve(vector=torch.tensor(samples[0][2]), user_id="accept-user", session_id="accept-session", top_k=10)
        assert hits, "当前用户/会话应能检索到证据"
        _, isolated=mem.retrieve(vector=torch.tensor(samples[0][2]), user_id="other-user", session_id="accept-session", top_k=10)
        assert not isolated, "不同用户不应检索到该用户记忆"
        return {"stage_count":len(ledger),"evidence_count":len(mem.evidence),"conflict_evidence_count":sum(bool(mem.evidence[e]["conflicts_with"]) for e in ids),"candidate_causal_edges":len(edges),"retrieval_hits":len(hits),"other_user_hits":len(isolated),"stage_ids_preserved":True}
    check("multilingual_stage_evolution_conflict_retrieval", stage_evolution)

    def long_text_and_checkpoint():
        mem=core.UnifiedCognitiveMemory(16, max_evidence=100)
        long_text=("设备在高温环境下运行，传感器记录温度、负载和风扇转速；新增证据需要追加阶段，不覆盖之前判断。"*160)
        vec=torch.arange(1,17,dtype=torch.float32)
        r=mem.observe(text=long_text,vector=vec,user_id="u",session_id="long",object_id="long-object",evidence_id="long-evidence",source="long-context",rationale="长文本持久化验收")
        assert len(mem.evidence[r["evidence_id"]]["text"])==len(long_text)
        state=mem.export_state()
        with tempfile.NamedTemporaryFile(prefix="v257_",suffix=".pkl",delete=False) as f: p=f.name
        try:
            with open(p,"wb") as f: pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL)
            with open(p,"rb") as f: restored=pickle.load(f)
            mem2=core.UnifiedCognitiveMemory(16,max_evidence=100); mem2.load_state(restored)
            assert mem2.evidence["long-evidence"]["text"]==long_text
            assert len(mem2.objects[("user:u","long-object")])==1
        finally:
            try: os.unlink(p)
            except OSError: pass
        return {"text_characters":len(long_text),"restored_characters":len(mem2.evidence["long-evidence"]["text"]),"restored_stage_count":len(mem2.objects[("user:u","long-object")]),"roundtrip":"pass"}
    check("long_text_memory_checkpoint_roundtrip", long_text_and_checkpoint)

    def causal_known_truth():
        rng=np.random.default_rng(args.seed)
        n=1200
        z=rng.normal(size=n)
        x=0.8*z+rng.normal(scale=.7,size=n)
        y=2.0*x+3.0*z+rng.normal(scale=.25,size=n)
        data={"Z":z,"X":x,"Y":y}
        scm=core.StructuralCausalModel(["Z","X","Y"],{"Z":[],"X":["Z"],"Y":["X","Z"]}).fit(data)
        adj=scm.adjusted_effect(data,"X","Y",["Z"])
        do0=scm.intervene({"X":0.0})["values"]["Y"]
        do1=scm.intervene({"X":1.0})["values"]["Y"]
        cf=scm.counterfactual({"Z":float(z[0]),"X":float(x[0]),"Y":float(y[0])},{"X":0.0})["counterfactual"]
        assert abs(adj["adjusted_effect"]-2.0)<.08, adj
        assert abs((do1-do0)-2.0)<.08, (do0,do1)
        assert math.isfinite(cf["Y"])
        return {"n":n,"known_effect":2.0,"adjusted_effect":round(adj["adjusted_effect"],5),"do_effect_delta":round(do1-do0,5),"counterfactual_y":round(cf["Y"],5),"test_type":"synthetic known-ground-truth SCM; validates implementation, not real-world causal discovery"}
    check("causal_known_ground_truth_sanity", causal_known_truth)

    def causal_model_persistence():
        rng=np.random.default_rng(args.seed+1); z=rng.normal(size=80); x=z+rng.normal(size=80); y=2*x+z+rng.normal(size=80)*.1
        scm=core.StructuralCausalModel(["Z","X","Y"],{"Z":[],"X":["Z"],"Y":["X","Z"]}).fit({"Z":z,"X":x,"Y":y})
        mem=core.UnifiedCognitiveMemory(8)
        mem.register_causal_model("accept-scm",scm,assumptions=["synthetic acceptance test"])
        result=scm.intervene({"X":1.0})
        expid=mem.record_causal_experiment("accept-scm","do",result)
        mem2=core.UnifiedCognitiveMemory(8); mem2.load_state(mem.export_state())
        assert "accept-scm" in mem2.causal_models and expid in mem2.causal_experiments
        return {"model_restored":True,"experiment_restored":True,"experiment_id":expid}
    check("causal_model_experiment_persistence", causal_model_persistence)

    def bounded_stress():
        count=max(20,min(int(args.stress_items),1200))
        mem=core.UnifiedCognitiveMemory(24,max_evidence=count+10)
        t0=time.perf_counter()
        for i in range(count):
            # Reuse a small number of prototypes to avoid an artificial all-unique concept explosion.
            vec=torch.zeros(24); vec[i%12]=1.0; vec[(i*7)%24]=0.1
            mem.observe(text=f"stress evidence {i}: multilingual memory stage sample",vector=vec,user_id="stress-user",session_id=f"s{i%4}",source="acceptance-stress",object_id=f"object-{i}",evidence_id=f"stress-{i}")
        elapsed=time.perf_counter()-t0
        assert len(mem.evidence)==count
        state=mem.export_state(); mem2=core.UnifiedCognitiveMemory(24,max_evidence=count+10); mem2.load_state(state)
        assert len(mem2.evidence)==count
        return {"items":count,"write_seconds":round(elapsed,4),"items_per_second":round(count/max(elapsed,1e-9),2),"restored_items":len(mem2.evidence),"scope":"Python memory ledger only; does not represent model inference, Android thermal or peak-RAM performance"}
    check("bounded_memory_stress", bounded_stress)

    failed=[k for k,v in report["checks"].items() if v["status"]!="pass"]
    report["summary"]={"passed":len(report["checks"])-len(failed),"failed":len(failed),"failed_checks":failed,"overall":"pass" if not failed else "fail"}
    report["limitations"]=[
        "这是设备侧工程验收脚本，包含已知真值的合成因果数据；不等于真实世界因果有效性证明。",
        "语言测试只验证脚本路由和标签长度；Stanza 模型准确率必须另用人工标注语料评测。",
        "记忆压力测试不等于完整神经网络训练/推理压力测试；Android 温控、峰值内存、后台回收仍需实机观察。",
        "概念树的语义拆分/合并质量仍需真实领域标注集和人工抽查。"
    ]
    out=Path(args.output)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(f"\n结果文件：{out.resolve()}")
    return 0 if not failed else 1

if __name__=="__main__":
    raise SystemExit(main())
