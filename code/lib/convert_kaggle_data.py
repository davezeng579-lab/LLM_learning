"""
Kaggle 数据集转换脚本
将 eCommercial Dataset + AI-Driven Consumer Behavior Dataset
转换为项目中文模板格式（用户画像 + 行为序列 + 商品画像 + Q&A）
"""
import csv
import os
import random
from collections import defaultdict

random.seed(42)

DATA_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/data/train_data'
KAGGLE_ECOMMERCE = os.path.expanduser('~/.cache/kagglehub/datasets/chowjoe6677/ecommercial-dataset-for-eda/versions/2')
KAGGLE_AI_CONSUMER = os.path.expanduser('~/.cache/kagglehub/datasets/ziya07/ai-driven-consumer-behavior-dataset/versions/1')

# ============ 映射表 ============

LEVEL_MAP = {
    'New': '普通用户',
    'Regular': '银卡会员',
    'VIP': '金卡会员',
    'SVIP': '黑卡会员',
}

BEHAVIOR_MAP = {
    'Browse': '浏览',
    'Cart': '加购',
    'Collect': '收藏',
    'Ad_Click': '广告点击',
}

PAYMENT_MAP_ECOMMERCE = {
    'Bank_Card': '银行卡',
    'WeChat': '微信支付',
    'Alipay': '支付宝',
}

CATEGORY_MAP_ECOMMERCE = {
    'Cosmetics': '美妆护肤',
    'Appliances': '家电',
    'Food': '食品生鲜',
    'Apparel': '服装鞋包',
    'Home_Goods': '家居用品',
    'Electronics': '数码电子',
}

CATEGORY_MAP_AI = {
    'Clothing': '服装',
    'Electronics': '数码电子',
    'Grocery': '食品杂货',
    'Books': '图书音像',
    'Furniture': '家具家居',
}

INCOME_MAP = {
    'Low': '低收入',
    'Medium': '中等收入',
    'High': '高收入',
}

GENDER_MAP = {
    'Male': '男',
    'Female': '女',
    'Other': '未知',
}

PAYMENT_MAP_AI = {
    'Credit Card': '信用卡',
    'Debit Card': '借记卡',
    'COD': '货到付款',
    'PayPal': 'PayPal',
}

AGE_GROUP_MAP = [
    (25, '18-24岁'),
    (35, '25-35岁'),
    (45, '36-45岁'),
    (55, '46-55岁'),
    (100, '56岁以上'),
]

def age_to_group(age):
    try:
        a = int(float(age))
    except (ValueError, TypeError):
        return '未知'
    for threshold, label in AGE_GROUP_MAP:
        if a <= threshold:
            return label
    return '未知'

CITY_TIER_MAP = {
    'Beijing': ('一线城市', '消费力强'),
    'Shanghai': ('一线城市', '消费力强'),
    'Guangzhou': ('一线城市', '消费力强'),
    'Shenzhen': ('一线城市', '消费力强'),
    'Hangzhou': ('新一线城市', '消费力中上'),
    'Chengdu': ('新一线城市', '消费力中上'),
    'Wuhan': ('新一线城市', '消费力中等'),
    "Xi'an": ('二线城市', '消费力中等'),
}

# ============ 数据集1: eCommerce 用户画像+行为序列 ============

def process_ecommerce_dataset():
    """处理 eCommercial Dataset → 用户画像 + 行为序列 + Q&A"""

    # 读取行为数据
    behaviors = defaultdict(list)
    with open(f'{KAGGLE_ECOMMERCE}/user_behavior.csv', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for r in reader:
            uid = r['user_id']
            behaviors[uid].append(r)

    # 读取订单数据
    orders = defaultdict(list)
    with open(f'{KAGGLE_ECOMMERCE}/order_transaction.csv', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for r in reader:
            uid = r['user_id']
            orders[uid].append(r)

    # 只取同时有行为和订单的用户
    common_users = set(behaviors.keys()) & set(orders.keys())
    print(f"eCommerce: {len(common_users)} users with both behaviors and orders")

    # 采样30个用户（确保多样性：每个等级+每个城市至少一个）
    sampled = []
    by_level = defaultdict(list)
    for u in common_users:
        lvl = behaviors[u][0].get('user_level', 'New')
        by_level[lvl].append(u)

    for lvl, users in by_level.items():
        n = max(8, len(users) // 4)
        sampled.extend(random.sample(users, min(n, len(users))))

    sampled = list(set(sampled))[:40]  # 最多40个
    print(f"Sampled {len(sampled)} users for profiles")

    # 生成用户画像
    profiles = []
    qa_lines = []
    new_uid = 2001  # 从 U2001 开始，避免和现有的 U1001-U1008 冲突

    for uid in sampled:
        b_list = behaviors[uid]
        o_list = orders[uid]

        # 汇总信息
        first = b_list[0]
        city = first.get('user_city', '未知')
        level_en = first.get('user_level', 'New')
        level_cn = LEVEL_MAP.get(level_en, '普通用户')

        city_tier, consumption = CITY_TIER_MAP.get(city, ('未知', '未知'))

        # 行为统计
        behavior_counts = defaultdict(int)
        for b in b_list:
            bt = BEHAVIOR_MAP.get(b.get('behavior_type', ''), '浏览')
            behavior_counts[bt] += 1

        # 订单统计
        order_categories = defaultdict(int)
        total_spent = 0.0
        payment_methods = set()
        for o in o_list:
            cat = CATEGORY_MAP_ECOMMERCE.get(o.get('product_category', ''), '其他')
            order_categories[cat] += 1
            try:
                total_spent += float(o.get('payment_amount', 0))
            except (ValueError, TypeError):
                pass
            pm = PAYMENT_MAP_ECOMMERCE.get(o.get('payment_method', ''), '其他')
            payment_methods.add(pm)

        top_category = max(order_categories, key=order_categories.get) if order_categories else '综合'

        # 生成用户画像
        profile = f"""用户画像：U{new_uid}
基础属性：城市={city}，城市等级={city_tier}，会员等级={level_cn}，消费力={consumption}。
行为统计：总浏览={behavior_counts.get('浏览', 0)}次，收藏={behavior_counts.get('收藏', 0)}次，加购={behavior_counts.get('加购', 0)}次，广告点击={behavior_counts.get('广告点击', 0)}次。
购物偏好：最常购买类目={top_category}，累计消费≈{total_spent:.0f}元，常用支付方式={'、'.join(payment_methods)}。
推荐理由：行为活跃度较高，可针对{top_category}类目做精准推荐和复购提醒。
"""
        profiles.append(profile)

        # 生成 Q&A
        qa = f"""问：用户U{new_uid}是哪个城市的什么等级用户？
答：用户U{new_uid}位于{city}（{city_tier}），会员等级为{level_cn}。
问：用户U{new_uid}最常购买什么类目？
答：用户U{new_uid}最常购买的类目是{top_category}，累计消费约{total_spent:.0f}元。
问：用户U{new_uid}适合什么推荐策略？
答：针对{top_category}类目做精准推荐、搭配推荐和复购提醒。
"""
        qa_lines.append(qa)

        new_uid += 1

    # 写入文件
    profile_path = f'{DATA_DIR}/ecommerce_kaggle_users.txt'
    with open(profile_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(profiles))
    print(f"Written {len(profiles)} user profiles to {profile_path}")

    qa_path = f'{DATA_DIR}/ecommerce_kaggle_qa.txt'
    with open(qa_path, 'w', encoding='utf-8') as f:
        f.write('\n<|EOS|>\n'.join(qa_lines))
    print(f"Written {len(qa_lines)} Q&A pairs to {qa_path}")

    return new_uid  # return next available UID


# ============ 数据集2: AI-Driven Consumer → 用户画像+商品画像 ============

def process_ai_consumer_dataset(start_uid):
    """处理 AI-Driven Consumer Behavior → 用户画像 + 商品画像 + Q&A"""

    users = defaultdict(list)
    with open(f'{KAGGLE_AI_CONSUMER}/consumer_behavior_dataset.csv', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for r in reader:
            uid = r['user_id']
            users[uid].append(r)

    print(f"AI Consumer: {len(users)} unique users")

    # 采样：确保购买/未购买、各收入等级、各性别均匀分布
    by_decision = defaultdict(list)
    for uid, rows in users.items():
        d = rows[0].get('purchase_decision', '0')
        by_decision[d].append(uid)

    sampled = []
    for d, u_list in by_decision.items():
        n = min(25, len(u_list))
        sampled.extend(random.sample(u_list, n))

    print(f"Sampled {len(sampled)} AI consumer users")

    profiles = []
    products = []
    qa_lines = []
    uid_counter = start_uid
    pid_counter = 3001

    for uid in sampled[:40]:
        rows = users[uid]
        r = rows[0]

        # 用户信息
        age = r.get('age', '未知')
        age_group = age_to_group(age)
        gender = GENDER_MAP.get(r.get('gender', 'Other'), '未知')
        income_en = r.get('income_level', 'Medium')
        income_cn = INCOME_MAP.get(income_en, '中等收入')
        location = r.get('location', '未知')
        category = CATEGORY_MAP_AI.get(r.get('category', ''), '其他')

        try:
            price = float(r.get('price', 0))
            discount = float(r.get('discount_applied', 0))
        except (ValueError, TypeError):
            price = 0
            discount = 0

        purchased = r.get('purchase_decision', '0') == '1'
        pages = r.get('pages_visited', '0')
        time_spent = r.get('time_spent', '0')
        rating = r.get('rating', '未知')
        payment = PAYMENT_MAP_AI.get(r.get('payment_method', ''), '其他')

        # 行为描述
        if purchased:
            action_desc = f"浏览{pages}页，停留{time_spent}秒后下单购买，支付方式={payment}，评分={rating}星"
        else:
            cart_status = '已加购但未下单' if r.get('add_to_cart') == '1' else '未加购'
            action_desc = f"浏览{pages}页，停留{time_spent}秒，{cart_status}"

        # 用户画像
        profile = f"""用户画像：U{uid_counter}
基础属性：年龄段={age_group}，性别={gender}，收入水平={income_cn}，所在地={location}。
兴趣标签：{category}。
近期行为：{action_desc}。
购买决策：{'已购买' if purchased else '未购买'}。
推荐理由：可针对{category}类目在{income_cn}人群中的偏好做个性化推荐。
"""
        profiles.append(profile)

        # 商品画像
        product = f"""商品画像：P{pid_counter}
商品类目：{category}
价格：{price:.2f}元，折扣={discount:.2f}元。
支付方式：{payment}。
适配人群：{age_group}、{income_cn}、对{category}感兴趣的{gender}性用户。
推荐理由：浏览{pages}页且{'最终购买' if purchased else '停留' + str(time_spent) + '秒'}，转化信号{'强' if purchased else '中等'}。
"""
        products.append(product)

        # Q&A
        qa = f"""问：用户U{uid_counter}最近浏览了哪个类目？
答：用户U{uid_counter}最近浏览了{category}类目，共浏览{pages}页，停留{time_spent}秒。
问：用户U{uid_counter}最终是否购买？
答：{'是，通过' + payment + '支付，评分' + str(rating) + '星' if purchased else '否，未完成购买'}。
问：用户U{uid_counter}适合推荐什么商品？
答：适合推荐{category}类目中价格在{price*0.7:.0f}-{price*1.3:.0f}元区间的{income_cn}友好型商品。
"""
        qa_lines.append(qa)

        uid_counter += 1
        pid_counter += 1

    # 写入文件
    profile_path = f'{DATA_DIR}/ecommerce_ai_consumer_users.txt'
    with open(profile_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(profiles))
    print(f"Written {len(profiles)} AI consumer user profiles to {profile_path}")

    product_path = f'{DATA_DIR}/ecommerce_ai_consumer_products.txt'
    with open(product_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(products))
    print(f"Written {len(products)} AI consumer product profiles to {product_path}")

    qa_path = f'{DATA_DIR}/ecommerce_ai_consumer_qa.txt'
    with open(qa_path, 'w', encoding='utf-8') as f:
        f.write('\n<|EOS|>\n'.join(qa_lines))
    print(f"Written {len(qa_lines)} Q&A pairs to {qa_path}")

    return uid_counter


# ============ 更新 stage 文件 ============

def update_stage_files():
    """将新生成的文件追加到 all_train_stage1.txt 和 all_train_stage2.txt"""

    new_files_stage1 = [
        'ecommerce_kaggle_users.txt',
        'ecommerce_ai_consumer_users.txt',
        'ecommerce_ai_consumer_products.txt',
    ]

    new_files_stage2 = [
        'ecommerce_kaggle_qa.txt',
        'ecommerce_ai_consumer_qa.txt',
    ]

    # Stage 1: 追加用户画像和商品画像（语料预训练）
    print("\n=== Updating all_train_stage1.txt ===")
    with open(f'{DATA_DIR}/all_train_stage1.txt', 'a', encoding='utf-8') as stage1:
        for fname in new_files_stage1:
            fpath = f'{DATA_DIR}/{fname}'
            if os.path.exists(fpath):
                with open(fpath, 'r', encoding='utf-8') as src:
                    content = src.read()
                stage1.write('\n<|EOS|>\n')
                stage1.write(content)
                print(f"  + {fname} appended to stage1")

    # Stage 2: 追加 Q&A（微调语料）
    print("\n=== Updating all_train_stage2.txt ===")
    with open(f'{DATA_DIR}/all_train_stage2.txt', 'a', encoding='utf-8') as stage2:
        for fname in new_files_stage2:
            fpath = f'{DATA_DIR}/{fname}'
            if os.path.exists(fpath):
                with open(fpath, 'r', encoding='utf-8') as src:
                    content = src.read()
                stage2.write('\n<|EOS|>\n')
                stage2.write(content)
                print(f"  + {fname} appended to stage2")

    print("\nDone!")


if __name__ == '__main__':
    print("=" * 60)
    print("Kaggle → Project Format Converter")
    print("=" * 60)

    print("\n[1/2] Processing eCommerce Dataset...")
    next_uid = process_ecommerce_dataset()

    print(f"\n[2/2] Processing AI Consumer Dataset (starting UID={next_uid})...")
    process_ai_consumer_dataset(next_uid)

    print("\n[3/3] Updating stage files...")
    update_stage_files()

    print("\n✅ All done!")
