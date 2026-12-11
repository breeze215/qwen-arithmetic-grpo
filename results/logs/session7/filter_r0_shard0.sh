set -e
echo '>>> /usr/bin/python3 -u passrate.py --adapter init/c5_hard --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/r0_shard0.csv --shard 0 --num_shards 2'
/usr/bin/python3 -u passrate.py --adapter init/c5_hard --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/r0_shard0.csv --shard 0 --num_shards 2
echo JOB_DONE
