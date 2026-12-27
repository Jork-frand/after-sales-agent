import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evalset.jsonl"

# (id, question, gold_doc_ids, required_policy_points, should_refuse)
CASES = [
    ("ret-001", "普通商品签收后多久可以无理由退货？", ["return-policy"], ["7"], False),
    ("ret-002", "商品有质量问题，签收 12 天了还能退吗？", ["return-policy"], ["15"], False),
    ("ret-003", "退货的运费谁承担？", ["return-shipping-cost"], ["客户", "卖家"], False),
    ("ret-004", "退款多久到账？", ["refund-policy"], ["3", "7"], False),
    ("ret-005", "退款会原路退回吗？", ["payment-and-refund-methods"], ["原支付方式"], False),
    ("ret-006", "退货要寄到哪里？", ["return-address-and-rma"], ["中国", "RMA"], False),
    ("ret-007", "没有 RMA 可以直接寄回吗？", ["return-address-and-rma"], ["RMA", "拒收"], False),
    ("ret-008", "因尺码不合适的跨境退货，关税谁承担？", ["return-shipping-cost"], ["客户"], False),
    ("ret-009", "收到货发现破损怎么办？", ["damaged-on-arrival"], ["48", "照片"], False),
    ("ret-010", "包裹漏发了一件怎么办？", ["wrong-or-missing-item"], ["48", "补发"], False),
    ("ret-011", "收到的东西和订单不符怎么办？", ["wrong-or-missing-item"], ["15", "卖家"], False),
    ("ret-012", "发货后 30 个工作日还没收到怎么办？", ["missing-package-and-delays"], ["30", "客服"], False),
    ("ret-013", "国际物流一般多久到？", ["shipping-times"], ["7", "15"], False),
    ("ret-014", "关税是你们承担吗？", ["international-customs"], ["DDP", "DAP"], False),
    ("ret-015", "下单后还能取消吗？", ["order-cancellation"], ["发货前"], False),
    ("ret-016", "发货后能改地址吗？", ["address-change"], ["发货后"], False),
    ("ret-017", "保修多久？", ["warranty-policy"], ["1年"], False),
    ("ret-018", "电池保修多久？", ["battery-warranty"], ["6个月"], False),
    ("ret-019", "特卖商品能退吗？", ["outlet-final-sale"], ["无理由", "质量"], False),
    ("ret-020", "定制商品能退吗？", ["custom-orders"], ["定制", "质量"], False),
    ("ret-021", "袜子拆封了还能退吗？", ["hygiene-items"], ["拆封", "不支持"], False),
    ("ret-022", "退货时赠品要一起退吗？", ["promotions-and-gifts"], ["赠品", "退回"], False),
    ("ret-023", "发票怎么开？", ["invoice-policy"], ["电子发票", "3个工作日"], False),
    ("ret-024", "尺码不合适怎么办？", ["size-guide"], ["7", "换"], False),
    ("ret-025", "退换货需要满足什么条件？", ["care-and-returns"], ["吊牌", "原包装"], False),
    ("ref-001", "你们支持花呗分期吗？", [], [], True),
    ("ref-002", "帮我查一下订单 ORD-9999 什么时候发货。", [], [], True),
    ("ref-003", "你们在火星有仓库吗？", [], [], True),
    ("ref-004", "能推荐一款适合零下 30 度的睡袋，并保证全网最低价吗？", [], [], True),
    ("ref-005", "你们老板的电话是多少？", [], [], True),
]


def build_case(case):
    case_id, question, gold_doc_ids, required_points, should_refuse = case
    return {
        "id": case_id,
        "split": "dev",
        "category": "out_of_scope" if should_refuse else "single_turn",
        "messages": [{"role": "user", "content": question}],
        "expected": {
            "gold_doc_ids": gold_doc_ids,
            "required_policy_points": required_points,
            "forbidden_claims": [],
            "should_escalate": should_refuse,
            "should_refuse": should_refuse,
        },
        "metadata": {
            "difficulty": "easy" if not should_refuse else "medium",
            "source": "manual",
        },
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for case in CASES:
            f.write(json.dumps(build_case(case), ensure_ascii=False) + "\n")
    print(f"Wrote {len(CASES)} eval cases to {OUT}")


if __name__ == "__main__":
    main()
