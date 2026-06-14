# Top Regression Cache Workflow

Build cache only:

```bash
H5_PATH=/path/to/input.h5 CACHE_REBUILD=true sub_scripts/cache_top_regression.sh
```

Predict from cache:

```bash
CHECKPOINT_PATH=/path/to/model.ckpt H5_PATH=/path/to/input.h5 sub_scripts/predict_top_regression_flow_cache.sh
```

Plot:

```bash
RUN_DIR=/path/to/run PREDICTION_CSV=predictions.csv sub_scripts/plot_top_regression_predictions.sh
```

Condor stalled-job check:

```bash
condor_q JOBID -af JobStatus RemoteHost RemoteUserCpu RemoteSysCpu MemoryUsage ResidentSetSize ImageSize DiskUsage
sleep 120
condor_q JOBID -af JobStatus RemoteHost RemoteUserCpu RemoteSysCpu MemoryUsage ResidentSetSize ImageSize DiskUsage
```

If CPU, disk, and RSS are flat while RSS/ImageSize are enormous, treat `JobStatus=2` as likely memory thrashing or a stalled process.
