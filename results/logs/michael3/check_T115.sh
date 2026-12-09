set -e
echo '>>> /usr/bin/python3 -u passrate.py --adapter init/c5_hard --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/T115_raw.csv --shard 0 --num_shards 1 --temp 1.15'
/usr/bin/python3 -u passrate.py --adapter init/c5_hard --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/T115_raw.csv --shard 0 --num_shards 1 --temp 1.15
echo JOB_DONE
