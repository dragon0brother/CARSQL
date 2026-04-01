from generate_index.src.BirdIndexer_new_2 import BirdIndexer
import os

# 定义路径
BIRD_DB_ROOT = "dev_20240627/dev_databases"



def main():
    # 获取所有数据库目录
    db_ids = [d for d in os.listdir(BIRD_DB_ROOT) if os.path.isdir(os.path.join(BIRD_DB_ROOT, d))]

    print(f"Found {len(db_ids)} databases. Starting indexing...")
    for db_id in db_ids:
        # BIRD 的标准结构是: folder_name/folder_name.sqlite
        db_path = os.path.join(BIRD_DB_ROOT, db_id, f"{db_id}.sqlite")

        if os.path.exists(db_path):
            try:
                indexer = BirdIndexer(db_path=db_path, db_id=db_id)
                indexer.build()
            except Exception as e:
                print(f"Error processing {db_id}: {e}")
        else:
            print(f"Warning: DB file not found for {db_id}")



if __name__ == "__main__":
    main()

print("索引构建完成！")
