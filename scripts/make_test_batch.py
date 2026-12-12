"""Make a fake batch to test the pipeline: python scripts/make_test_batch.py train.txt data/batch_00.csv [n]"""
import random, sys
src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random(7).sample(ids, n)
with open(dst, "w") as f:
    f.write("image_id,label\n")
    f.writelines(f"{i},{i.split('/')[0]}\n" for i in rows)
print(f"wrote {n} rows to {dst}")
