"""Synthetic development cases. Keep source coverage and required / excluded values separate."""


import re


def token(t):
    return (r"(?<!\d)" if t[0].isdigit() else "") + re.escape(t)


def revision_controls():
    docs = {
        "青岚.txt": "青岚计划的申请期限原为30天，自2024年6月1日起改为15天。以上期限按自然日计算。",
        "春禾.txt": "春禾补贴的办理时限由20天调整为12天。材料齐全后方可办理。",
        "松塔.txt": "松塔设备的保修期原为2年，自2023年1月1日起延长至3年，其中展示机为1年。请留存购买凭证。",
        "白桥.txt": "白桥项目的报销上限原为600元，自2025年3月1日起调整为800元，临时人员除外。财务每月结算。",
        "青峰.txt": "青峰计划的申请期限拟于2024年6月1日由30天改为10天，尚未批准。",
        "西岸甲.txt": "西岸公寓的租赁期限原为4年，自2022年5月1日起改为3年。其他规定不变。",
        "西岸乙.txt": "西岸公寓的租赁期限原为4年，自2022年5月1日起改为2年。以双方签字为准。",
        "远帆原.txt": "远帆项目的申诉期限原为25天。申请人应当妥善保管受理凭证。",
        "远帆新.txt": "远帆项目的申诉期限自2025年4月1日起改为18天。统一使用电子表格。",
        "北岭.txt": "北岭公约规定租赁期限最长为八年（2020年修订版改为6年）。当事人应在签约前核对文本。",
        "海棠.txt": "海棠项目的申请期限原为14天。海棠项目的公示期限自2023年1月1日起改为7天。",
    }
    # Ordered components, forbidden competing values, and each required document.
    cases = [
        ("青岚计划的申请期限是多少天？", "30天 2024年6月1日 15天", "", "青岚"),
        ("青岚计划修订前的申请期限是多少天？", "30天", "15天", "青岚"),
        ("青岚计划修订后的申请期限是多少天？", "15天", "30天", "青岚"),
        ("2024年5月31日青岚计划的申请期限是多少天？", "30天", "15天", "青岚"),
        ("2024年6月1日青岚计划的申请期限是多少天？", "15天", "30天", "青岚"),
        ("青岚计划2025年的申请期限是多少天？", "15天", "30天", "青岚"),
        ("春禾补贴的办理时限是多少天？", "20天 12天", "", "春禾"),
        ("松塔设备的保修期是几年？", "2年 2023年1月1日 3年 展示机 1年", "", "松塔"),
        ("松塔设备修订后展示机的保修期是几年？", "展示机 1年", "2年 3年", "松塔"),
        ("白桥项目修订后的报销上限是多少元？", "800元 临时人员除外", "600元", "白桥"),
        ("远帆项目的申诉期限是多少天？", "25天 2025年4月1日 18天", "", "远帆原 远帆新"),
        ("北岭公约规定租赁期限最长是几年？", "八年 2020年 6年", "", "北岭"),
        ("北岭公约修订后规定租赁期限最长是几年？", "6年", "八年", "北岭"),
    ]
    for q in (
        "2024年青岚计划的申请期限是多少天？",
        "2024年3月1日春禾补贴的办理时限是多少天？",
        "白桥项目修订后临时人员的报销上限是多少元？",
        "青峰计划修订后的申请期限是多少天？",
        "西岸公寓修订后的租赁期限是几年？",
        "海棠项目修订后的申请期限是多少天？",
        "北岭公约2019年规定租赁期限最长是几年？",
        "青岚计划2024年2月30日的申请期限是多少天？",
        "南风计划修订后的申请期限是多少天？",
    ):
        cases.append((q, "", "", ""))
    items, keys = [], {}
    for i, (q, required, forbidden, names) in enumerate(cases, 1):
        qid = f"versions-{i}"
        anchors = []
        for name in names.split():
            source = name + ".txt"
            anchors.append(dict(source=source, page=0, anchor=docs[source].split("。")[0]))
        items.append(dict(id=qid, q=q, expect="hit" if names else "miss", evidence=anchors))
        if names:
            patterns = [r"[\s\S]*?".join(token(t) for t in required.split())]
            patterns.extend(r"^(?![\s\S]*" + token(t) + ")" for t in forbidden.split())
            keys[qid] = dict(title=required + ("，排除 " + forbidden if forbidden else ""), patterns=patterns)
    return docs, items, keys
