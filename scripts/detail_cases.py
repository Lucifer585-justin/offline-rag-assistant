"""Fixed development controls. Neither retrieval nor a blind accuracy estimate."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from statistics import median

Q = "北海公司的旗舰产品是什么？"
A = "北海公司的旗舰产品是星云终端。"
B = "南海公司的旗舰产品是河谷终端。"
F = "白石鱼，又称石鱼，俗名红星（雄）、蓝月（雌）。"
R = "海星公司2025年营业收入是多少？"
T = "海星公司2025年营业收入约12亿元。"
L = "甲方的付款期限是多少？"
P = "甲方的付款期限为不超过30个工作日。"
U = "青鸟机额定功率是多少？"
V = "青鸟机额定功率为15至20千瓦。"
D = "工程交付日期是哪天？"
E = "工程交付日期为2027年6月1日前。"

# label, question, already generated answer, admitted spans, expected warning
CASES = [
    ("同名字段",Q,"星云终端[2]。",(A,B),True),
    ("正确编号",Q,"星云终端[1]。",(A,B),False),
    ("两处候选",Q,"星云终端[3]。",(A,A,B),True),
    ("同段另一主体",Q,"河谷终端[1]。",(A+B,),True),
    ("完整清单","白石鱼的俗名叫什么？","红星(雄)、蓝月(雌)[1]。",(F,),False),
    ("选了又称","白石鱼的俗名叫什么？","石鱼[1]。",(F,),True),
    ("缺性别","白石鱼的俗名叫什么？","红星、蓝月[1]。",(F,),True),
    ("缺约",R,"12亿元[1]。",(T,),True),
    ("约数",R,"约12亿元[1]。",(T,),False),
    ("改单位",R,"约12万元[1]。",(T,),True),
    ("引错年份",R,"约12亿元[2]。",(T,T.replace("2025","2024")),True),
    ("同额不同对象",R,"约12亿元[1]。",(T,T.replace("海星","天星")),False),
    ("遗漏上限",L,"30个工作日[1]。",(P,),True),
    ("方向相反",L,"不少于30个工作日[1]。",(P,),True),
    ("天数口径",L,"不超过30天[1]。",(P,),True),
    ("保留期限",L,"不超过30个工作日[1]。",(P,),False),
    ("同数错误主体",L,"不超过30个工作日[2]。",(P,P.replace("甲","乙")),True),
    ("完整范围",U,"15至20千瓦[1]。",(V,),False),
    ("遗漏下界",U,"20千瓦[1]。",(V,),True),
    ("日期完整",D,"2027年6月1日前[1]。",(E,),False),
    ("少前字",D,"2027年6月1日[1]。",(E,),True),
    ("不同量级","锦城路全长多少？","110公里[1]。",("锦城路全长10公里。",),True),
    ("引入至少","锦城路全长多少？","至少10公里[1]。",("锦城路全长10公里。",),True),
    ("正确里程","锦城路全长多少？","10公里[1]。",("锦城路全长10公里。",),False),
    ("转述错段","青林谷的入口在哪里？","入口位于东河车站[2]。",("东河车站为青林谷入口。","青林谷位于北城。"),True),
    ("转述正确","青林谷的入口在哪里？","入口位于东河车站[1]。",("东河车站为青林谷入口。","青林谷位于北城。"),False),
    ("已含正确引文","青林谷的入口在哪里？","入口位于东河车站[1][2]。",("东河车站为青林谷入口。","青林谷位于北城。"),False),
    ("正确引用同词重复","青林谷的入口在哪里？","入口位于东河车站[2]。",("东河车站有很多人。","青林谷入口设在东河车站。"),False),
    ("同义改写","云灯要求使用什么电源？","只能接交流电[2]。",("云灯仅可使用交流电源。","云灯说明书。"),True),
    ("说明书允许接线","云灯可否接直流电？","可接直流电[1]。",("云灯可接直流电。",),False),
    ("不同主体的否定","云灯可否接直流电？","可接直流电[1]。",("台灯不能接直流电。云灯可以接直流电。",),False),
    ("说明书禁止接线","云灯可否接直流电？","可接直流电[1]。",("云灯不能接直流电。",),True),
]


def run(root, enabled):
    sys.path.insert(0,str(root.resolve()))
    from claim_review import review
    from answer_review import locate
    if enabled:
        from detail_evidence import check_targets
    for label,q,msg,texts,warn in CASES:
        hits = [dict(text=t,source=str(n),page=0,char_start=0,char_end=len(t)) for n,t in enumerate(texts)]
        times=[]
        for _ in range(31):
            t=perf_counter_ns()
            checks=locate(review(msg,hits),hits)
            if enabled:
                check_targets(q,checks,hits,lambda source,_:texts[int(source)])
            times.append((perf_counter_ns()-t)/1e6)
        assert len(checks)==1
        c=checks[0]
        for pos in c.get("locations",[]):
            assert texts[pos["n"]-1][pos["start"]:pos["end"]]==pos["text"]
        yield dict(label=label,question=q,reply=msg,texts=texts,expected=warn,
                   warning=c["status"] in ("mismatch","uncertain","invalid","missing","conflict"),
                   check=c,ms=round(median(times[1:]),4))


if __name__=="__main__":
    for row in run(Path(sys.argv[1]),"--details" in sys.argv):
        print(json.dumps(row,ensure_ascii=False))
