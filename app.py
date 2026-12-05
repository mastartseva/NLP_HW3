import asyncio
import json

import pandas as pd
import streamlit as st

from warhammer.__main__ import CACHE, DATA, setup_retrieval
from warhammer.assistants import REGISTRY, Assistant
from warhammer.core import ROOT, settings
from warhammer.e5 import encoder_profile, retrieval_settings
from warhammer.llm import LOCAL_QWEN, Cache, LLM, LLMError, ProviderUnavailable, RetryLater, models

st.set_page_config(page_title="Warhammer 40K — RAG Research Platform", layout="wide")
st.html("""<style>
button[data-testid="stBaseButton-primaryFormSubmit"] { color: #171b22; }
</style>""")
st.title("Warhammer 40K — RAG Research Platform")
cfg = retrieval_settings(settings())
stats_file = DATA / "processed/statistics.json"
if stats_file.exists():
    try:
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        values = [stats.get(key) for key in ("documents", "chunks", "pdf_pages")]
        if any(value is not None and type(value) is not int for value in values):
            raise ValueError("Некорректные счётчики корпуса")
    except (OSError, ValueError, AttributeError):
        st.warning("Статистика корпуса недоступна. Проверьте processed/statistics.json.")
    else:
        for column, label, value in zip(st.columns(3), ["Статьи", "Чанки", "Страницы PDF"], values):
            if value is not None:
                column.metric(label, f"{value:,}".replace(",", "\u202f"))

local_rag = st.toggle("Локальный Qwen для RAG", help=(
    "Для QA и Compare. Требуется llama-server на этой машине, порт 18083. "
    "Бейзлайны GPT-OSS и GigaChat используют собственные модели."
))
qa, compare, results, debug = st.tabs(["QA Assistant", "Compare", "Benchmark Results", "Debug"])


@st.cache_resource(show_spinner=False)
def retrieval_session(config_json):
    from warhammer.core import Settings
    return setup_retrieval(Settings.model_validate_json(config_json))


async def run_answer(name, text):
    spec = REGISTRY[name]
    use_local = bool(local_rag and spec.search)
    alias = "local" if use_local else spec.model
    aliases = {"local": LOCAL_QWEN} if use_local else models()
    aliases[alias].credentials()
    search = retrieval_session(cfg.model_dump_json()) if spec.search else None
    async with LLM(Cache(CACHE), aliases) as llm:
        try:
            response = await Assistant(name, llm, search, cfg.retrieval, model=alias).answer(text)
        except RetryLater as error:
            if use_local and error.category == "connection_error":
                raise ProviderUnavailable("Нет связи с локальным Qwen. Запустите llama-server на порту 18083") from error
            raise
    response.diagnostics["generator"] = aliases[alias].model
    return response


with qa:
    left, right = st.columns([5, 3], gap="large")
    with left:
        selected = st.selectbox("Архитектура", list(REGISTRY), index=2,
                                format_func=lambda name: REGISTRY[name].name)
        with st.form("qa", border=False):
            question = st.text_area("Вопрос", placeholder="Кто такой Робут Жиллиман?", max_chars=600)
            submitted = st.form_submit_button("Получить ответ", type="primary")
            search_only = st.form_submit_button("Найти источники без LLM")
        if submitted or search_only:
            st.session_state.pop("response", None)
            st.session_state.pop("local_search", None)
            if not question.strip():
                st.info("Введите вопрос по вселенной Warhammer 40,000.")
            else:
                try:
                    with st.spinner("Выполняю запрос…"):
                        if search_only:
                            search = retrieval_session(cfg.model_dump_json())
                            hits = search.hybrid(question.strip(), cfg.retrieval.rank_depth)[:cfg.retrieval.top_k]
                            st.session_state.local_search = (question.strip(), [hit.chunk for hit in hits])
                        else:
                            st.session_state.response = asyncio.run(run_answer(selected, question))
                except ProviderUnavailable as error:
                    st.warning(f"{error}. Для локального поиска выберите «Найти источники без LLM».")
                except (LLMError, OSError, ValueError, RuntimeError) as error:
                    st.error(str(error))
                    if (search_only and encoder_profile() == "frida"
                            or encoder_profile() == "e5" and not (DATA / "index-e5/checkpoint.json").is_file()):
                        st.link_button("Скачать готовый индекс E5 и корпус",
                                       "https://github.com/mastartseva/NLP_HW3/releases/tag/e5-index-v1")
                        st.caption("После распаковки укажите WARHAMMER_DATA по инструкции к релизу "
                                   "и запустите Streamlit с WARHAMMER_ENCODER=e5.")
        response = st.session_state.get("response")
        local_search = st.session_state.get("local_search")
        if local_search:
            st.caption(f"{cfg.embedding.model} · гибридный поиск · {local_search[0]}")
            st.write(f"Найдено фрагментов: {len(local_search[1])}")
        if response:
            st.divider()
            st.subheader(REGISTRY[response.assistant_id].name)
            st.caption(" · ".join(filter(None, [response.question, response.diagnostics.get("generator")])))
            st.write(response.answer)
            st.caption(f"{response.latency:.2f} с · {response.calls} API-вызовов · "
                       f"{response.cache_hits} из кеша")
    with right:
        st.subheader("Источники")
        if response or local_search:
            sources = response.sources if response else local_search[1]
            if not sources:
                st.caption("Совпадений нет. Попробуйте другую формулировку." if local_search
                           else "Для этого ответа цитат нет.")
            for source in sources:
                with st.expander(source.title):
                    st.caption(source.chunk_id)
                    if source.source_url:
                        st.link_button("Открыть источник", source.source_url)
                    st.text(source.text)
        else:
            st.caption("Здесь появятся найденные фрагменты и источники ответа.")

with compare:
    with st.form("compare", border=False):
        names = st.multiselect("Ассистенты для сравнения", list(REGISTRY), default=["naive", "multihop"],
                               max_selections=3, format_func=lambda name: REGISTRY[name].name)
        comparison_question = st.text_area("Общий вопрос", max_chars=600)
        compare_submitted = st.form_submit_button("Сравнить", type="primary")
    if compare_submitted:
        st.session_state.pop("comparison", None)
        if len(names) < 2 or not comparison_question.strip():
            st.info("Выберите хотя бы двух ассистентов и введите вопрос.")
        else:
            compared = {}
            with st.spinner("Получаю ответы…"):
                for name in names:
                    try:
                        compared[name] = asyncio.run(run_answer(name, comparison_question))
                    except (LLMError, OSError, ValueError, RuntimeError) as error:
                        compared[name] = str(error)
            st.session_state.comparison = compared
    compared = st.session_state.get("comparison", {})
    if compared:
        for column, (name, result) in zip(st.columns(len(compared)), compared.items(), strict=True):
            with column:
                st.subheader(REGISTRY[name].name)
                if isinstance(result, str):
                    st.error(result)
                    continue
                st.caption(" · ".join(filter(None, [result.question, result.diagnostics.get("generator")])))
                st.write(result.answer)
                st.caption(f"{result.latency:.2f} с · {result.calls} API-вызовов · "
                           f"{result.cache_hits} из кеша")
                if result.sources:
                    st.caption("Источники")
                    for source in result.sources:
                        st.text(source.title)


def render_results():
    reports_dir = DATA / "results"
    paths = sorted(reports_dir.rglob("summary.json"))
    available_splits = {}
    candidate_dev = ROOT / "results/full-index-e5-dev.json"
    if encoder_profile() == "e5" and candidate_dev.is_file():
        available_splits["Набор v2 · dev"] = candidate_dev
    for split in ("dev", "test"):
        names = ([f"retrieval-e5-{split}.json"] if encoder_profile() == "e5" else
                 [f"retrieval-full-{split}.json", f"retrieval-{split}-local.json"])
        for name in names:
            candidate = ROOT / "results" / name
            if candidate.exists():
                available_splits[split] = candidate
                break
    local_report = reports_dir / "retrieval-only.json"
    if local_report.exists():
        available_splits = {"Локальный прогон": local_report, **available_splits}
    selected_split = st.selectbox("Выборка RetrievalQA", list(available_splits)) if available_splits else None
    search = available_splits.get(selected_split)
    if search:
        run = json.loads(search.read_text())
        st.subheader("Поиск · RetrievalQA")
        st.caption(f"{run['split']} · {run['examples']} вопросов · глубина {run['depth']}")
        embed = run.get("embedding")
        if embed:
            st.caption(f"Векторная модель · {embed['model']}")
        checks = run.get("exact_dense")
        if checks:
            st.caption(f"Для {len(checks)} запросов оценки первой десятки сверены с полным перебором "
                       f"{checks[0]['compared']:,} векторов.".replace(",", " "))
        rows = []
        for method, values in run["summary"].items():
            for namespace, level in [("doc", "Документы"), ("chunk", "Чанки")]:
                rows.append({"Поиск": method, "Уровень": level, "MRR": values[f"{namespace}_mrr"],
                             "Recall@5": values[f"{namespace}_recall@5"],
                             "Recall@10": values[f"{namespace}_recall@10"]})
        st.dataframe(rows, hide_index=True)
        chart = pd.DataFrame(rows).pivot(index="Поиск", columns="Уровень", values="Recall@5")
        st.bar_chart(chart, y_label="Recall@5")
    frida_path = ROOT / "results/frida-candidates-dev.json"
    if frida_path.is_file():
        with st.expander("Что изменилось после переранжирования FRIDA"):
            frida_run = json.loads(frida_path.read_text())
            st.caption(f"RetrievalQA dev · {frida_run['questions']} вопросов. "
                       "Гибрид BM25 и E5 ищет по полному корпусу. FRIDA меняет порядок кандидатов.")
            pairs = []
            for depth in frida_run["candidate_depths"]:
                for method, label in (("hybrid", "BM25 + E5"), ("hybrid_then_frida", "С FRIDA")):
                    scores = frida_run["groups"][f"{method}@{depth}"]["summary"]
                    pairs.append({"Кандидатов": depth, "Поиск": label, "Recall@5 статей": scores["doc_recall@5"],
                                  "Recall@5 фрагментов": scores["chunk_recall@5"], "MRR статей": scores["doc_mrr"]})
            st.dataframe(pairs, width="stretch", hide_index=True)
            st.download_button("Скачать ранги до и после FRIDA", frida_path.read_bytes(),
                               file_name=frida_path.name, mime="application/json")
    pilot_path = ROOT / "results/reviewed-v2-dev-comparison.csv"
    if pilot_path.is_file():
        with st.expander("Локальный dev-пилот Qwen2.5"):
            groups = {"Пять общих вопросов": "pilot", "RetrievalQA": "retrievalqa",
                      "MultiHopQA": "multihopqa", "HallucinationQA": "hallucinationqa"}
            group = st.radio("Сравнение конфигураций", list(groups), horizontal=True)
            frame = pd.read_csv(pilot_path)
            columns = {"model": "Модель", "config": "Конфигурация", "attempted": "Попыток",
                       "editorial_correct": "Верных ответов", "errors": "Ошибок формата",
                       "median_seconds_attempted": "Медиана, с", "requests": "Вызовов LLM"}
            st.dataframe(frame.loc[frame["group"] == groups[group], list(columns)].rename(columns=columns),
                         width="stretch", hide_index=True)
            st.caption("Каждая конфигурация получила те же пять dev-вопросов в своей группе. "
                       "Правильность проверена по тексту ответа и эталону.")
            st.download_button("Скачать все сравнения в CSV", pilot_path.read_bytes(),
                               file_name=pilot_path.name, mime="text/csv")
    agentic_path = ROOT / "results/reviewed-v2-agentic-comparison.json"
    if agentic_path.is_file():
        with st.expander("MultiHop и Corrective · до и после"):
            st.caption("MultiHop дал пять точных ответов. Для каждого из пяти dev-вопросов "
                       "нашлась одна статья с обоими фактами.")
            groups = json.loads(agentic_path.read_text())["groups"]
            config = st.selectbox("Конфигурация dev-прогона", list(groups))
            pairs = groups[config]["pairs"]
            st.dataframe([{"Вопрос": pair["after"]["queries"][0] if pair["after"].get("queries") else pair["id"],
                           "До": pair["before"]["answer"] or pair["before"]["status"],
                           "После": pair["after"]["answer"] or pair["after"]["status"]} for pair in pairs],
                         width="stretch", hide_index=True)
            st.download_button("Скачать пары ответов и поисковые запросы", agentic_path.read_bytes(),
                               file_name=agentic_path.name, mime="application/json")
    if not paths:
        st.info("В локальном каталоге пока нет отчётов команды benchmark.")
    else:
        pick = st.selectbox("Прогон", paths, format_func=lambda path: str(path.parent.relative_to(reports_dir)))
        entries = json.loads(pick.read_text())
        datasets = sorted({row["dataset"] for row in entries})
        subset = st.multiselect("Датасеты", datasets, default=datasets)
        filtered = [row for row in entries if row["dataset"] in subset]
        if filtered:
            frame = pd.DataFrame(filtered).drop(columns="metric_counts", errors="ignore")
            st.dataframe(frame, width="stretch", hide_index=True)
            from warhammer.experiment import SUMMARY_FIELDS
            selected_dataset = st.selectbox("Метрика по датасету", subset)
            dataset_rows = frame.loc[frame.dataset == selected_dataset]
            metrics = [SUMMARY_FIELDS[selected_dataset], "em", "doc_mrr", "point_f1", "joint_evidence_recall",
                       "all_context_quotes", "abstention_f1"]
            available = list(dict.fromkeys(metric for metric in metrics
                                          if metric in dataset_rows and dataset_rows[metric].notna().any()))
            if available:
                metric = st.selectbox("Показатель", available)
                chart = dataset_rows[["assistant", metric]].dropna()
                if len(chart):
                    st.bar_chart(chart.set_index("assistant"))
            error_file = pick.with_name("errors.json")
            if error_file.exists():
                with st.expander("Примеры ошибок"):
                    st.dataframe([row for row in json.loads(error_file.read_text()) if row["dataset"] in subset],
                                 width="stretch", hide_index=True)

with results:
    try:
        render_results()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        st.warning("Не удалось прочитать отчёт. Проверьте JSON-файлы выбранного прогона.")

with debug:
    response = st.session_state.get("response")
    if not response:
        st.info("Для диагностики выполните запрос в QA Assistant.")
    else:
        st.caption("Поисковые запросы")
        for query in response.queries:
            st.text(query)
        if response.retrieved:
            st.dataframe([{"title": hit.chunk.title, "chunk_id": hit.chunk.chunk_id, **hit.scores}
                          for hit in response.retrieved], hide_index=True, width="stretch")
        with st.expander("Контекст, переданный модели"):
            for hit in response.context:
                st.markdown(f"**{hit.chunk.title}**")
                st.text(hit.chunk.text)
        if response.diagnostics:
            st.json(response.diagnostics)
