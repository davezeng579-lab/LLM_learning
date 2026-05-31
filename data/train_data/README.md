# Training Data

This directory stores small, tracked source corpora for the teaching demo.

Current corpus theme: synthetic ecommerce user profile, product profile, intent, interest, and behavior data.

Tracked source files:

- `ecommerce_profiles.txt`: synthetic user profiles, interest tags, and recent intent.
- `ecommerce_behavior_events.txt`: synthetic browsing/search/cart/order behavior sequences.
- `ecommerce_intent_qa.txt`: unified Q&A samples for intent and recommendation text.
- `ecommerce_user_intent_bindings.txt`: compact user-intent-product binding samples to reduce ID mixups.
- `ecommerce_real_session_targeted_qa.txt`: targeted R500x real-session Q&A for conversion status, operation actions, decision reasons, general session-intent rules, and disambiguation from U100x synthetic users. Expanded through R5032 for conversion / bounce / exploration / comparison-intent patterns.
- `ecommerce_paraphrase_targeted_qa.txt`: targeted paraphrase Q&A for recommendation, preference, operation, and intent-method prompts.
- `ecommerce_product_profiles.txt`: synthetic product profiles, attributes, selling points, and fit scenarios.
- `ecommerce_product_attribute_qa.txt`: unified Q&A samples for product attributes and user-product matching.
- `ecommerce_public_dummyjson_products.txt`: internet-sourced fake product samples rewritten from DummyJSON Products API.
- `ecommerce_public_product_catalog_bulk.txt`: larger public fake product catalog converted from DummyJSON Products and Fake Store API.
- `ecommerce_public_api_products_qa.txt`: additional public fake product Q&A converted from DummyJSON Products, Fake Store API Products, and Platzi Fake Store Products.
- `ecommerce_public_api_carts_qa.txt`: public fake shopping-cart Q&A converted from DummyJSON Carts and Fake Store API Carts.
- `ecommerce_context_qa.txt`: retrieval-style context QA samples. Each block gives compact facts such as `资料：DP1001类目=...` before the question so the model can learn to answer from supplied context instead of memorizing every long-tail ID.
- `ecommerce_real_uci_online_shoppers_sessions.txt`: anonymized real ecommerce session samples converted from the UCI Online Shoppers Purchasing Intention Dataset.
- `ecommerce_real_uci_online_retail_transactions.txt`: anonymized real customer transaction sequences converted from the UCI Online Retail Dataset.
- `ecommerce_kaggle_users.txt`: 40 user profiles converted from Kaggle eCommerce 500-user behavior+order dataset.
- `ecommerce_kaggle_qa.txt`: 40 Q&A pairs for Kaggle eCommerce users.
- `ecommerce_ai_consumer_users.txt`: 40 user profiles converted from Kaggle AI-Driven Consumer Behavior 5000-user dataset.
- `ecommerce_ai_consumer_products.txt`: 40 product profiles for AI consumer behavior dataset.
- `ecommerce_ai_consumer_qa.txt`: 40 Q&A pairs for AI consumer behavior users.

Generated file:

- `all_train_stage1.txt`: generated corpus for product catalog pretraining; every source file is separated with `<|EOS|>`. Regenerated after public ecommerce API and context-QA expansion.
- `all_train_stage2.txt`: generated fine-tuning corpus that repeats local user/profile/intent/product-match examples 12x and compact context-QA samples 2x, also separated with `<|EOS|>`.
- `all_train.txt`: concatenation of stage 1 and stage 2 files for inspection; ignored by Git because it can grow large.

Privacy note: all user IDs, product IDs, behavior records, and local products here are fictional teaching samples. Internet-sourced product samples use fake product APIs intended for teaching, testing, and prototyping. UCI session samples are anonymous aggregate browsing-session features. UCI retail transaction samples use anonymous `CustomerID` values and contain no names, addresses, or contact details.

Public API sources used for the latest expansion:

- DummyJSON Products: https://dummyjson.com/products
- DummyJSON Carts: https://dummyjson.com/carts
- Fake Store API Products/Carts: https://fakestoreapi.com/
- Platzi Fake Store Products: https://api.escuelajs.co/api/v1/products

Raw JSON is stored under `data/raw/public_ecommerce/`. Unused FakeStore user data was removed from the project, and DummyJSON reviewer name/email fields were stripped from the raw product snapshot before keeping it.
