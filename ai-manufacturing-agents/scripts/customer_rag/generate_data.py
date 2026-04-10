"""
造数脚本：向 customer_kb_documents 写入创维风格客服知识库正文（退换货、保修、安装等）。
运行：python scripts/customer_rag/generate_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MYSQL_DATABASE  # noqa: E402
from common.db import ensure_database_exists, get_engine, init_tables  # noqa: E402

DOCS = [
    (
        "退换货政策",
        "售后",
        """
        自签收次日起7日内，产品出现性能故障且未经拆修，可凭发票与完整包装申请退货；15日内可申请换货。
        大家电安装后非质量问题退货可能产生折旧与运费，具体以当地服务中心判定为准。
        线上订单请在原购买渠道提交售后单，线下渠道请联系购机门店。
        """,
    ),
    (
        "整机保修说明",
        "保修",
        """
        整机保修期一般为一年，主要部件保修期按产品说明书执行，以购机发票日期为准；无发票则按出厂日期顺延。
        保修范围不包括人为损坏、不可抗力、非授权拆机维修。申请保修请拨打官方服务热线或预约上门检测。
        延保服务需在整机标准保修期内购买，具体条款以延保合同为准。
        """,
    ),
    (
        "安装与移机",
        "服务",
        """
        电视及大家电首次安装通常包含标准挂架/座装，墙体特殊或附加线材可能产生材料费。
        预约安装请至少提前24小时，服务人员上门前会电话确认地址与时间段。
        移机服务需另行收费，旧机拆除请注意断电与墙体安全。
        """,
    ),
    (
        "发票与物流查询",
        "订单",
        """
        电子发票可在订单详情页下载，纸质发票可按需申请邮寄。物流信息以承运商回传为准，显示签收后请及时验机。
        如外包装破损请当面拒收并联系客服备案。赠品与主商品分开发货时，物流单号可能不同。
        """,
    ),
]


def main() -> None:
    ensure_database_exists()
    engine = get_engine()
    init_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM customer_kb_chunks"))
        conn.execute(text("DELETE FROM customer_kb_documents"))
    for title, cat, body in DOCS:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO customer_kb_documents (title, category, body)
                    VALUES (:title, :category, :body)
                    """
                ),
                {"title": title, "category": cat, "body": body.strip()},
            )
    print(f"已写入 {len(DOCS)} 条文档到 {MYSQL_DATABASE}.customer_kb_documents（请先执行 ingest_chunks.py 分块）。")


if __name__ == "__main__":
    main()
