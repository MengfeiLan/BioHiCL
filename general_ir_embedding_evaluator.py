import logging
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.models import SentenceBERT
from beir.retrieval.search.dense import DenseRetrievalExactSearch
from beir.retrieval.evaluation import EvaluateRetrieval

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 1. Download  load the SciFact dataset
dataset = "scifact"
# dataset = "nfcorpus"
# dataset = "scidocs"
# dataset = "trec-covid-v2"
url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/" + dataset + ".zip"

data_path = util.download_and_unzip(url, "datasets")
corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")

# 2. Initialize SciBERT model
# model_name = "./fine_tuned_lora_0.3"
# model_name = "BAAI/bge-base-en-v1.5"
# model_name = "BAAI/bge-base-en-v1.5"
# model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
# model_name = "bisectgroup/BiCA-small"
# model_name = "facebook/contriever"
# model_name = "fine_tuned_lora/BioHiCL_no_ancestor"
# model_name = "LunaLan07/BioHiCL-base"
# model_name = "fine_tuned_lora/BioHiCL_best_ready_to_upload"
# model_name = "fine_tuned_lora/BioHiCL_no_depth"
# model_name = "fine_tuned_lora/BioHiCL"
# model_name = "fine_tuned_lora/BioHiCL_no_L_MSE"
# model_name = "fine_tuned_lora/BioHiCL_no_L_Con"
# model_name = "fine_tuned_lora/BioHiCL_no_LoRA"
# model_name = "fine_tuned_lora_large/BioHiCL"
# model_name = "fine_tunedBiCA-small/BioHiCL"
# model_name = "fine_tunedcontriever/BioHiCL"
# model_name = "fine_tunedBiomedNLP-BiomedBERT-base-uncased-abstract/BioHiCL"
model_name = "fine_tunede5-large-v2/BioHiCL"
# model_name = "fine_tunedbge-base-en-v1.5\BioHiCL"
# model_name = "fine_tunedbge-large-en-v1.5\BioHiCL"
# model_name = "./fine_tunedbge-base-en-v1.5/BioHiCL_no_LoRA"
# model_name = "kamalkraj/BioSimCSE-BioLinkBERT-BASE"
model = SentenceBERT(model_name)

# 3. Initialize Dense Retriever
retriever = DenseRetrievalExactSearch(model, batch_size=16)

# 4. Retrieve results
top_k = 10  # top 10 documents per query
results = retriever.search(corpus, queries, top_k=top_k, score_function="cos_sim")

# 5. Evaluate
k_values = [1, 3, 5, 10]
ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results, k_values=k_values)

# 6. Log the results
logger.info(f"NDCG: {ndcg}, MAP: {_map}, Recall: {recall}, Precision: {precision}")
