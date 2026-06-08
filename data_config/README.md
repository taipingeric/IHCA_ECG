# Data Config

Put split CSV files here:

- `train.csv`
- `val.csv`
- optional `test.csv`

Each CSV must contain:

```csv
pat_id,class,filename
P2140,0,P2140_226.pckl
```

Set `folder_path` in `config.json` to the folder containing the pickle ECG files.
