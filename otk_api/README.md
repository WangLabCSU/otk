# OTK Prediction API

High-performance Scientific Computing API for ecDNA (extrachromosomal DNA) Prediction Service based on the [OTK](https://github.com/WangLabCSU/otk) and [GCAP](https://github.com/shixiangwang/gcap) projects.

[![PyPI version](https://badge.fury.io/py/otk-ecdna.svg)](https://pypi.org/project/otk-ecdna/)

## 🌐 Public API Address

**Production API**: http://biotree.top:38123/otk/

**API Base URL**: http://biotree.top:38123/otk/api/v1/

## ✨ Features

- **Intelligent Resource Scheduling**: Automatically selects optimal model and available resources
- **Model Management**: Auto-discovers models from `models/` directory
- **Data Validation**: Comprehensive integrity checks during upload
- **Asynchronous & Synchronous Processing**: Supports both async tasks and sync predictions
- **Real-time Statistics**: Task counts, processing times, resource usage
- **User-friendly Web Interface**: For task upload, status viewing, and management
- **Complete REST API**: Supports curl and other HTTP clients
- **Multi-language Support**: English and Chinese interfaces
- **Job Record Management**: Task metadata retained permanently, results for 3 days
- **Security**: Job IDs are masked in web interface for privacy

## 📦 Installation

### From PyPI

```bash
pip install otk-ecdna
```

### Start API Server

```bash
# Start with default settings (base path /otk)
otk api

# Custom port
otk api --port 8080

# Serve at root path
otk api --base-path ""

# Development mode with auto-reload
otk api --reload

# Multiple workers
otk api --workers 4
```

### From Source

```bash
git clone https://github.com/WangLabCSU/otk.git
cd otk/otk
pip install -e .

# Start API
otk api
```

## 📡 API Documentation

### 1. Health Check

**Endpoint**: `GET /api/v1/health`

**Response**:
```json
{
  "status": "healthy",
  "version": "1.2.0",
  "gpu_available": false,
  "gpu_count": 0,
  "cpu_count": 192,
  "active_jobs": 0,
  "queue_size": 0
}
```

### 2. Submit Prediction (Async)

**Endpoint**: `POST /api/v1/predict`

**Parameters**:

- `file`: CSV file with prediction data

**Response**:
```json
{
  "id": "af0e5298-b326-40ca-83b5-76f54ad212e6",
  "status": "pending",
  "created_at": "2026-02-12T09:54:25.495083",
  "validation_report": {
    "is_valid": true,
    "errors": [],
    "warnings": ["Optional column missing: intersect_ratio, using default value 1.0"]
  }
}
```

### 3. Submit Prediction (Sync)

**Endpoint**: `POST /api/v1/predict-sync`

**Parameters**:

- `file`: CSV file with prediction data

**Response**:

- Returns CSV file directly for immediate use in pipelines

### 4. ASCN Directory Preprocessing and Prediction

Four separate JSON endpoints accept an ASCAT, FACETS, or Sequenza **results
directory on the API server**; they do not upload files from the client or
accept URLs. The server process must be able to read the directory and any
metadata file throughout the job. See the project README for the required
file naming and pairing. Use the existing prediction endpoints for gene-level
CSV input.

| Endpoint | Operation | Response |
|---|---|---|
| `POST /api/v1/preprocess-predict` | Preprocess and predict | Async job JSON |
| `POST /api/v1/preprocess-predict-sync` | Preprocess and predict | Prediction CSV |
| `POST /api/v1/preprocess` | Preprocess only | Async job JSON |
| `POST /api/v1/preprocess-sync` | Preprocess only | Preprocessed CSV |

JSON fields:

- `input_path` (required): ASCN result directory path on the server.
- `gene_build` (optional): `hg19` or `hg38`; default `hg38`.
- `extra_info` (optional): metadata CSV path on the server.
- `overlap` (optional): minimum gene overlap from 0 to 1; default `1.0`.
- `model` (optional, prediction endpoints only): available model name; if
  omitted, `xgb_new` is used.
- `timeout` (optional, prediction endpoints only): worker timeout in seconds,
  from 1 to 86400; default 300. Synchronous requests return HTTP 504 when the
  worker is terminated at this limit.

Example, using a local service started with `otk api --base-path ""`:

```bash
curl --fail-with-body http://127.0.0.1:8000/api/v1/preprocess-predict \
  -H 'Content-Type: application/json' \
  -d '{"input_path":"/data/ascat_results","model":"xgb_new","gene_build":"hg19","extra_info":"/data/samples.csv","overlap":1.0}'
```

Save the returned `id`, then use the existing `GET /api/v1/jobs/{job_id}`
and `GET /api/v1/jobs/{job_id}/download` endpoints to check status and
download the result. Preprocessing errors are reported as failed jobs.
To return a CSV directly, call the corresponding `-sync` endpoint:

```bash
curl --fail-with-body http://127.0.0.1:8000/api/v1/preprocess-sync \
  -H 'Content-Type: application/json' \
  -d '{"input_path":"/data/ascat_results","gene_build":"hg19"}' \
  -o preprocessed.csv
```

Synchronous responses also include an `X-Job-ID` header for the existing
status and download endpoints. Job cleanup removes generated results, not
the input directory or metadata file.

**Security:** `input_path` and `extra_info` must resolve inside the configured
ASCN data root. The default root is `otk_api/data`; set `OTK_ASCN_DATA_ROOT` or
`ascn.data_root` to the server's trusted input directory before starting the
service. Paths outside that root return HTTP 403. The API does not provide
authentication, so also restrict access to trusted users and avoid exposing
the service directly to an untrusted network.

### 5. Get Task Status

**Endpoint**: `GET /api/v1/jobs/{job_id}`

**Response**:
```json
{
  "id": "af0e5298-b326-40ca-83b5-76f54ad212e6",
  "status": "completed",
  "progress": 1.0,
  "completed_at": "2026-02-12T09:54:26.292634"
}
```

### 6. Download Results

**Endpoint**: `GET /api/v1/jobs/{job_id}/download`

**Response**:

- Returns CSV file with prediction results

### 7. Get Statistics

**Endpoint**: `GET /api/v1/statistics`

**Response**:
```json
{
  "total_jobs": 28,
  "completed_jobs": 14,
  "failed_jobs": 13,
  "avg_processing_time": 0.605,
  "cpu_jobs": 14,
  "gpu_jobs": 5
}
```

## 📊 Data Format Requirements

### Minimal Required Columns

For basic prediction, your CSV file only needs these **minimum columns**:

| Column     | Description       |
|------------|-------------------|
| `sample`   | Sample ID         |
| `gene_id`  | Gene identifier   |
| `segVal`   | Segment value     |

However, for optimal prediction accuracy, we recommend including as many features as possible.

### Recommended Columns

The three minimal columns are sufficient to validate and queue a CSV, but not
to guarantee a scientifically complete prediction. `xgb_new` requires measured
`minor_cn`, `purity`, `ploidy`, `AScore`, `pLOH`, `cna_burden`, and `CN1`–`CN19`.
If any required value is missing or null, prediction fails with a clear error
instead of substituting a biological default. ASCN directory endpoints compute
these fields before prediction.

| Column         | Description                          | Required by API | Auto-fill Default |
|----------------|--------------------------------------|-----------------|-------------------|
| `sample`       | Sample ID                            | ✅ Yes          | -                 |
| `gene_id`      | Gene identifier (e.g., ENSG00000284662) | ✅ Yes      | -                 |
| `segVal`       | Gene total copy number               | ✅ Yes          | -                 |
| `minor_cn`     | Minor copy number                    | Required by models that use it | Not imputed |
| `purity`       | Tumor purity                         | Required by models that use it | Not imputed |
| `ploidy`       | Ploidy level                         | Required by models that use it | Not imputed |
| `AScore`       | Aneuploidy score                     | Required by models that use it | Not imputed |
| `pLOH`         | Proportion of autosomal genome with LOH | Required by models that use it | Not imputed |
| `cna_burden`   | Fraction of called autosomal bases with non-neutral total CN | Required by models that use it | Not imputed |
| `CN1` to `CN19` | Sigminer-compatible copy-number signature exposures | Required by models that use them | Not imputed |

### Optional Columns

| Column           | Description                          | Auto-fill Behavior               |
|------------------|--------------------------------------|----------------------------------|
| `type`           | Cancer type (e.g., BRCA, LUAD)       | Auto-converts to `type_*` columns |
| `age`            | Sample age                           | Filled with 60 when model needs it |
| `gender`         | Gender (0/1 or Male/Female)          | Filled with 0 when model needs it |
| `intersect_ratio`| Intersection ratio                   | Filled with 1.0 only when model needs it |
| `y`              | Ground truth label (for validation)  | Not used in prediction            |

### Auto-Generated Features

The system automatically generates these features - **you do NOT need to provide them**:

| Feature Type    | Columns                          | Source                              |
|-----------------|----------------------------------|-------------------------------------|
| Cancer Type     | `type_BLCA`, `type_BRCA`, ... (24 columns) | Converted from `type` column |
| Gene Frequency  | `freq_Linear`, `freq_BFB`, `freq_Circular`, `freq_HR` | Matched from `gene_id` using precomputed prior data |

### Cancer Types

The following cancer types are supported (for `type` column):

```
BLCA, BRCA, CESC, COAD, DLBC, ESCA, GBM, HNSC,
KICH, KIRC, KIRP, LGG, LIHC, LUAD, LUSC, OV,
PRAD, READ, SARC, SKCM, STAD, THCA, UCEC, UVM
```

If an invalid cancer type is provided, all `type_*` columns will be set to 0.

### Example Data

**Minimal input (3 columns):**
```csv
sample,gene_id,segVal
TCGA-TEST-01,ENSG00000284662,3.2
TCGA-TEST-01,ENSG00000187634,2.5
```

**Recommended input (with type column):**
```csv
sample,gene_id,segVal,minor_cn,purity,ploidy,AScore,pLOH,cna_burden,age,gender,type,CN1,CN2,CN3,CN4,CN5,CN6,CN7,CN8,CN9,CN10,CN11,CN12,CN13,CN14,CN15,CN16,CN17,CN18,CN19
TCGA-TEST-01,ENSG00000284662,3.2,1.1,0.85,2.8,12.5,0.15,0.25,65,1,LUSC,0.1,0.2,0.3,0.1,0.05,0.05,0.05,0.05,0.02,0.02,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01
```

**Alternative: Using pre-encoded type_* columns:**
```csv
sample,gene_id,segVal,minor_cn,purity,ploidy,AScore,pLOH,cna_burden,type_BRCA,type_LUAD,...(other type_* columns),CN1,CN2,...
TCGA-TEST-01,ENSG00000284662,3.2,1.1,0.85,2.8,12.5,0.15,0.25,1,0,...,0.1,0.2,...
```

### Data Validation

The API validates your data and returns a detailed report:

```json
{
  "validation_report": {
    "is_valid": true,
    "errors": [],
    "warnings": [
      "Optional column missing: intersect_ratio, will use default value 1.0",
      "CN signature columns incomplete: found 15/19 columns",
      "Missing type column, cannot validate cancer type"
    ],
    "info": {
      "total_rows": 100,
      "unique_samples": 50,
      "unique_genes": 100
    }
  }
}
```

## 🎯 Prediction Output

### Output Format

The prediction result CSV includes:

| Column                         | Description                          |
|--------------------------------|--------------------------------------|
| `sample`                       | Sample ID                            |
| `gene_id`                      | Gene identifier                      |
| `prediction_prob`              | Probability of ecDNA occurrence      |
| `prediction`                   | Binary prediction (0=no, 1=yes)      |
| `sample_level_prediction_label` | Overall sample prediction label       |
| `sample_level_prediction`      | Sample type code (0=nofocal, 1=noncircular, 2=circular) |

### Example Output

```csv
sample,gene_id,prediction_prob,prediction,sample_level_prediction_label,sample_level_prediction
TCGA-TEST-01,ENSG00000284662,0.000279,0,nofocal,0
TCGA-TEST-01,ENSG00000187634,0.002650,0,nofocal,0
TCGA-TEST-01,ENSG00000243073,0.000036,0,nofocal,0
```

## 🌐 Web Interface

The API includes a user-friendly web interface:

### Access

- **Homepage**: http://biotree.top:38123/otk/
- **Task Upload**: http://biotree.top:38123/otk/web/upload
- **Task List**: http://biotree.top:38123/otk/web/jobs
- **Statistics**: http://biotree.top:38123/otk/web/stats

### Language Support

- Add `?lang=en` for English: http://biotree.top:38123/otk/?lang=en
- Add `?lang=zh` for Chinese: http://biotree.top:38123/otk/?lang=zh

## 📁 Project Structure

```
otk_api/
├── api/                  # API implementation
│   ├── main.py           # FastAPI application
│   ├── predictor_wrapper.py  # Prediction job handler
│   └── routes/           # API endpoints
├── config.yml           # Configuration file
├── models/              # Model storage
│   └── baseline/         # Example model
├── uploads/              # Uploaded files
├── results/              # Prediction results
├── logs/                 # Log files
├── start_api.sh          # Startup script
└── README.md             # This documentation
```

## ⚠️ Important Notes

1. **Job ID Security**: Save your Job ID securely for async tasks. It's needed to query status and download results.

2. **Data Retention**: 
  - **Result files**: Automatically deleted after 3 days
  - **Job records**: Kept permanently for audit purposes

3. **File Size Limit**: Maximum upload size is 100MB

4. **Processing Time**: Depends on data size and server load, typically 1-5 seconds per sample

5. **Error Handling**: If you receive an error, check your data format and try again

## 🛠️ Troubleshooting

### Common Issues

1. **File Upload Errors**

  - Ensure your file is a valid CSV
  - Check that all required columns are present
  - Verify file size is under 100MB

2. **Prediction Failed**

  - Check server logs for detailed error messages
  - Verify your data format matches requirements
  - Try with a smaller dataset first

3. **API Unresponsive**

  - Check if the server is running
  - Verify network connectivity
  - Try the health check endpoint

## 📞 Support

For questions or issues:

1. **GitHub Issues**: [OTK Repository](https://github.com/WangLabCSU/otk/issues)
2. **Email**: Contact the maintainers
3. **Documentation**: This README and API endpoints

## 📄 License

This project uses the Academic Non-Commercial Software License; see
the project [LICENSE](../LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

**Last Updated**: April 25, 2026
**Version**: 1.2.0
**PyPI**: https://pypi.org/project/otk-ecdna/
**Maintainers**: Wang Lab @ CSU
