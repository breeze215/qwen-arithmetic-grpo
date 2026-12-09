set -e
echo '>>> /usr/bin/python3 -u predict.py --prompt p0 --max_new 64 --output evals/base_p0_64.csv'
/usr/bin/python3 -u predict.py --prompt p0 --max_new 64 --output evals/base_p0_64.csv
echo '>>> /usr/bin/python3 -u predict.py --prompt p0 --max_new 128 --output evals/base_p0_128.csv'
/usr/bin/python3 -u predict.py --prompt p0 --max_new 128 --output evals/base_p0_128.csv
echo '>>> /usr/bin/python3 -u predict.py --prompt p1 --max_new 128 --output evals/base_p1_128.csv'
/usr/bin/python3 -u predict.py --prompt p1 --max_new 128 --output evals/base_p1_128.csv
echo '>>> /usr/bin/python3 -u baseline.py train --steps 150 --output runs/baseline'
/usr/bin/python3 -u baseline.py train --steps 150 --output runs/baseline
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/baseline/adapter --prompt p0 --max_new 64 --output evals/baseline_p0_64.csv'
/usr/bin/python3 -u predict.py --adapter runs/baseline/adapter --prompt p0 --max_new 64 --output evals/baseline_p0_64.csv
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/baseline/adapter --prompt p0 --max_new 128 --output evals/baseline_p0_128.csv'
/usr/bin/python3 -u predict.py --adapter runs/baseline/adapter --prompt p0 --max_new 128 --output evals/baseline_p0_128.csv
echo JOB_DONE
