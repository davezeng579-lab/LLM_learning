"""
真实电商测试集生成脚本
数据源: Olist Brazilian E-Commerce (100k真实订单) + Clickstream (20k顾客)
输出: data/test_data/ 下的 Q&A 测试文件

测试集 vs 训练集区别:
- 训练集: 合成中文电商用户画像/商品/行为 + Kaggle 行为数据
- 测试集: 真实巴西电商(Olist) + 英文合成电商(Clickstream)
- 分布不同 → 可测试模型的泛化能力
"""
import csv
import os
import random
from collections import defaultdict

random.seed(12345)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_DIR = f'{BASE_DIR}/data/test_data'
OLIST_DIR = os.path.expanduser('~/.cache/kagglehub/datasets/olistbr/brazilian-ecommerce/versions/2')
CLICK_DIR = os.path.expanduser('~/.cache/kagglehub/datasets/wafaaelhusseini/e-commerce-transactions-clickstream/versions/1')

os.makedirs(TEST_DIR, exist_ok=True)

# ============================================================
# 数据集 1: Olist Brazilian E-Commerce (真实数据)
# ============================================================

def load_csv(path, encoding='utf-8-sig'):
    with open(path, encoding=encoding) as f:
        return list(csv.DictReader(f))

def load_olist():
    """加载全部 Olist 表并做关联"""
    print("Loading Olist...")
    customers = {r['customer_id']: r for r in load_csv(f'{OLIST_DIR}/olist_customers_dataset.csv')}
    orders = load_csv(f'{OLIST_DIR}/olist_orders_dataset.csv')
    items = load_csv(f'{OLIST_DIR}/olist_order_items_dataset.csv')
    payments = load_csv(f'{OLIST_DIR}/olist_order_payments_dataset.csv')
    reviews = load_csv(f'{OLIST_DIR}/olist_order_reviews_dataset.csv')
    products = {r['product_id']: r for r in load_csv(f'{OLIST_DIR}/olist_products_dataset.csv')}
    cat_trans = {r['product_category_name']: r['product_category_name_english']
                 for r in load_csv(f'{OLIST_DIR}/product_category_name_translation.csv')}

    # 关联订单→顾客
    for o in orders:
        o['_customer'] = customers.get(o['customer_id'], {})

    # 关联订单→支付
    order_payments = defaultdict(list)
    for p in payments:
        order_payments[p['order_id']].append(p)

    # 关联订单→商品项
    order_items_map = defaultdict(list)
    for it in items:
        it['_product'] = products.get(it['product_id'], {})
        cat_pt = it['_product'].get('product_category_name', '')
        it['_category_en'] = cat_trans.get(cat_pt, cat_pt)
        order_items_map[it['order_id']].append(it)

    # 关联订单→评论
    order_reviews = {}
    for rv in reviews:
        oid = rv['order_id']
        if oid not in order_reviews or rv.get('review_comment_message'):
            order_reviews[oid] = rv

    print(f"  {len(orders)} orders, {len(customers)} customers, {len(items)} items, "
          f"{len(payments)} payments, {len(reviews)} reviews, {len(products)} products")

    return customers, orders, order_payments, order_items_map, order_reviews, products, cat_trans


def generate_olist_tests(customers, orders, order_payments, order_items_map, order_reviews, products, cat_trans):
    """从 Olist 生成测试 Q&A"""
    tests = []

    # 取 delivered 订单，按顾客分组
    delivered = [o for o in orders if o['order_status'] == 'delivered']

    # 找有评论的订单（确保数据丰富）
    has_review = [o for o in delivered if o['order_id'] in order_reviews
                  and order_reviews[o['order_id']].get('review_comment_message')]

    # 采样 30 个不同顾客
    customer_orders = defaultdict(list)
    for o in delivered:
        customer_orders[o['customer_id']].append(o)

    # 选订单最多的前 30 个顾客
    top_customers = sorted(customer_orders.items(), key=lambda x: -len(x[1]))[:30]

    for cid, c_orders in top_customers:
        cust = customers.get(cid, {})
        city = cust.get('customer_city', '未知').title()
        state = cust.get('customer_state', '未知')

        # 取该顾客最近的一个订单
        latest = sorted(c_orders, key=lambda o: o.get('order_purchase_timestamp', ''), reverse=True)[0]
        oid = latest['order_id']
        purchase_date = latest.get('order_purchase_timestamp', '')[:10]
        delivery_date = latest.get('order_delivered_customer_date', '')[:10]

        # 支付信息
        pmts = order_payments.get(oid, [])
        total_paid = sum(float(p.get('payment_value', 0)) for p in pmts)
        pmt_types = set(p.get('payment_type', '') for p in pmts)
        pmt_type_str = '/'.join(pmt_types)

        # 商品信息
        o_items = order_items_map.get(oid, [])
        item_count = len(o_items)
        categories = list(set(it.get('_category_en', 'unknown') for it in o_items))

        # 评论
        rv = order_reviews.get(oid, {})
        score = rv.get('review_score', '?')
        comment = (rv.get('review_comment_message', '') or rv.get('review_comment_title', ''))[:80]

        # 该顾客历史统计
        total_orders = len(c_orders)
        all_categories = set()
        total_spent = 0
        for o in c_orders:
            for p in order_payments.get(o['order_id'], []):
                total_spent += float(p.get('payment_value', 0))
            for it in order_items_map.get(o['order_id'], []):
                all_categories.add(it.get('_category_en', 'unknown'))

        # 生成测试 Q&A
        test_id = f"T1001-{city[:3].upper()}"

        qa_pairs = f"""=== 测试用例: {test_id} (Olist 真实巴西电商) ===
问：用户{test_id}来自哪个城市？
答：{city}, {state}（巴西）。

问：用户{test_id}历史购买了多少订单？
答：{total_orders}个订单。

问：用户{test_id}累计消费金额约多少？
答：约{total_spent:.0f}巴西雷亚尔(BRL)。

问：用户{test_id}最近一次购买是什么时候？
答：{purchase_date}，订单包含{item_count}件商品。

问：用户{test_id}最近订单的支付方式是？
答：{pmt_type_str}，支付总额{total_paid:.2f} BRL。

问：用户{test_id}最近买了什么类目的商品？
答：{', '.join(categories[:3])}。

问：用户{test_id}最近订单的评价如何？
答：评分{score}/5星。{'评论: ' + comment if comment else '无文字评论'}。

问：用户{test_id}最常购买的类目是什么？
答：{', '.join(sorted(all_categories)[:4])}。
"""
        tests.append(qa_pairs)

    return tests


# ============================================================
# 数据集 2: Clickstream E-Commerce (合成但字段丰富)
# ============================================================

def load_clickstream():
    print("\nLoading Clickstream...")
    base = CLICK_DIR
    customers = {r['customer_id']: r for r in load_csv(f'{base}/customers.csv')}
    orders = load_csv(f'{base}/orders.csv')
    products = {r['product_id']: r for r in load_csv(f'{base}/products.csv')}
    events = load_csv(f'{base}/events.csv')

    # 关联 session→customer
    session_customer = {}
    for s in load_csv(f'{base}/sessions.csv'):
        session_customer[s['session_id']] = s['customer_id']

    # 关联顾客
    for o in orders:
        o['_customer'] = customers.get(o['customer_id'], {})

    # 顾客→订单
    customer_orders = defaultdict(list)
    for o in orders:
        customer_orders[o['customer_id']].append(o)

    # 顾客→事件(行为)
    customer_events = defaultdict(list)
    for e in events:
        sid = e['session_id']
        cid = session_customer.get(sid)
        if cid:
            customer_events[cid].append(e)

    # 事件→商品
    for e in events:
        pid = e.get('product_id', '').replace('.0', '')  # "93.0" → "93"
        if pid and pid in products:
            e['_product'] = products[pid]
        else:
            e['_product'] = {}

    print(f"  {len(customers)} customers, {len(orders)} orders, "
          f"{len(events)} events, {len(products)} products")

    return customers, orders, products, events, customer_orders, customer_events


def generate_clickstream_tests(customers, orders, products, events, customer_orders, customer_events):
    """从 Clickstream 生成测试 Q&A — 使用完整事件流"""
    tests = []

    # 选订单最多的前 30 个顾客
    top_customers = sorted(customer_orders.items(), key=lambda x: -len(x[1]))[:30]

    for cid, c_orders in top_customers:
        cust = customers.get(cid, {})
        name = cust.get('name', 'Unknown')
        country = cust.get('country', '?')
        age = cust.get('age', '?')
        signup = cust.get('signup_date', '?')
        marketing = cust.get('marketing_opt_in', 'False')

        # 最新订单 (orders.csv 有完整字段)
        latest = sorted(c_orders, key=lambda o: o.get('order_time', ''), reverse=True)[0]
        order_time = latest.get('order_time', '')[:10]
        method = latest.get('payment_method', '?')
        discount = latest.get('discount_pct', '0')
        total = latest.get('total_usd', '0')
        device = latest.get('device', '?')
        source = latest.get('source', '?')

        # 事件行为统计 (从 events.csv)
        evts = customer_events.get(cid, [])
        page_views = sum(1 for e in evts if e.get('event_type') == 'page_view')
        add_to_carts = sum(1 for e in evts if e.get('event_type') == 'add_to_cart')
        purchases = sum(1 for e in evts if e.get('event_type') == 'purchase')

        # 浏览过的商品类目
        viewed_categories = set()
        purchased_products = []
        for e in evts:
            prod = e.get('_product', {})
            cat = prod.get('category', '')
            if cat: viewed_categories.add(cat)
            if e.get('event_type') == 'purchase':
                pname = prod.get('name', '')
                if pname: purchased_products.append(pname)

        # 历史总消费
        lifetime_spent = sum(float(o.get('total_usd', 0)) for o in c_orders)

        test_id = f"T2001-{name.split()[0][:4].upper()}"

        qa_pairs = f"""=== 测试用例: {test_id} (Clickstream 合成电商 — 含浏览行为) ===
问：用户{test_id}来自哪个国家？
答：{country}，年龄{age}岁，{'接受营销' if marketing == 'True' else '未接受营销'}。

问：用户{test_id}历史购买了多少订单？
答：{len(c_orders)}个订单，总消费约{lifetime_spent:.0f} USD。

问：用户{test_id}的浏览行为如何？
答：浏览{page_views}个商品页，加购{add_to_carts}次，购买{purchases}次。

问：用户{test_id}最近浏览过哪些商品类目？
答：{'、'.join(sorted(viewed_categories)[:5]) or '未记录'}。

问：用户{test_id}最近一次订单的支付方式是？
答：{method}，折扣{discount}%，实付{total} USD，设备={device}，来源={source}。

问：用户{test_id}最近一次购买是什么时候？
答：{order_time}。

问：用户{test_id}曾经购买过什么商品？
答：{'、'.join(purchased_products[:4]) or '未记录'}。

问：用户{test_id}注册时间是什么时候？
答：{signup}。
"""
        tests.append(qa_pairs)

    return tests


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("生成真实电商测试集")
    print("=" * 60)

    # Olist
    customers, orders, order_payments, order_items_map, order_reviews, products, cat_trans = load_olist()
    olist_tests = generate_olist_tests(customers, orders, order_payments, order_items_map,
                                        order_reviews, products, cat_trans)

    olist_path = f'{TEST_DIR}/olist_test_qa.txt'
    with open(olist_path, 'w', encoding='utf-8') as f:
        f.write('\n<|EOS|>\n'.join(olist_tests))
    print(f"✅ Olist: {len(olist_tests)} test cases → {olist_path}")

    # Clickstream
    cs_cust, cs_orders, cs_products, cs_events, cs_co, cs_ce = load_clickstream()
    cs_tests = generate_clickstream_tests(cs_cust, cs_orders, cs_products, cs_events, cs_co, cs_ce)

    cs_path = f'{TEST_DIR}/clickstream_test_qa.txt'
    with open(cs_path, 'w', encoding='utf-8') as f:
        f.write('\n<|EOS|>\n'.join(cs_tests))
    print(f"✅ Clickstream: {len(cs_tests)} test cases → {cs_path}")

    # 合并测试集
    all_path = f'{TEST_DIR}/all_test_qa.txt'
    with open(all_path, 'w', encoding='utf-8') as f:
        f.write('\n<|EOS|>\n'.join(olist_tests + cs_tests))
    print(f"✅ Combined: {len(olist_tests) + len(cs_tests)} test cases → {all_path}")

    print(f"\n📊 测试集统计:")
    print(f"  Olist (真实巴西):     {len(olist_tests)} 用例 × 8 Q&A = {len(olist_tests)*8} 个问答")
    print(f"  Clickstream (合成):   {len(cs_tests)} 用例 × 8 Q&A = {len(cs_tests)*8} 个问答")
    print(f"  总计:                 {(len(olist_tests)+len(cs_tests))*8} 个问答")
