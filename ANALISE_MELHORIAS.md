# Análise técnica do Citatia (código + UX/UI)

## Resumo executivo
O projeto tem uma proposta relevante, porém concentra muitas responsabilidades em `app.py`, mistura regras de negócio com interface, e traz riscos de confiabilidade (modelagem de probabilidade sem treino real), segurança (ausência de validação de entradas), e experiência de uso (fluxo pouco guiado para o usuário).

---

## 1) Pontos de melhoria no código

### 1.1 Arquitetura e organização
**Achado:** `app.py` acumula lógica de integração com APIs, processamento de PDF, geração de relatório, UI e seção de doação.

**Sugestão:** separar por camadas/módulos:
- `services/external_apis.py` (Semantic Scholar/Crossref/Google Sheets)
- `services/nlp.py` (tema e keywords)
- `services/report.py` (PDF)
- `services/scoring.py` (métrica de relevância)
- `ui/pages/main.py` (Streamlit)

**Benefício:** manutenção mais simples, menor acoplamento e testes mais fáceis.

### 1.2 Confiabilidade de rede e tratamento de erros
**Achado:** chamadas `requests.get/post` sem `timeout`, sem retry/backoff e sem tratamento robusto para falhas de schema JSON.

**Sugestão:**
- adicionar `timeout` explícito;
- usar `response.raise_for_status()`;
- fallback quando campos como `externalIds`/`title` vierem ausentes;
- padronizar erros em funções que retornem `(dados, erro)`.

**Benefício:** menos travamentos e mensagens de erro mais claras.

### 1.3 Modelo de probabilidade sem treino
**Achado:** `ArticlePredictor` cria uma rede neural aleatória a cada execução e usa o resultado para comunicação de “probabilidade” ao usuário.

**Sugestão:**
- remover o modelo até existir dataset e pipeline de treino;
- substituir por uma métrica transparente (ex.: score heurístico baseado em número de artigos, citações médias e tendência temporal);
- mostrar limitações metodológicas ao usuário.

**Benefício:** evita falsa precisão e melhora credibilidade científica.

### 1.4 Performance e cache
**Achado:** downloads de stopwords e consultas externas são refeitas com frequência.

**Sugestão:**
- usar `@st.cache_data` em funções de consulta e processamento repetitivo;
- mover `nltk.download('stopwords')` para etapa de setup ou proteção condicional;
- evitar escrever sempre `uploaded_article.pdf` com nome fixo (risco de colisão).

**Benefício:** app mais rápido e estável.

### 1.5 Segurança e privacidade
**Achado:** coleta de nome/email sem política de privacidade ou consentimento explícito.

**Sugestão:**
- adicionar aviso de LGPD (finalidade, retenção, exclusão);
- validar e normalizar email;
- mover URLs/chaves para variáveis de ambiente.

**Benefício:** redução de risco regulatório e mais confiança do usuário.

### 1.6 Qualidade de código e testes
**Achado:** sem suíte de testes automatizados e com funções longas.

**Sugestão:**
- criar testes unitários para extração de keywords, parsing de API e geração de score;
- usar `ruff`/`black` e tipagem (`mypy` opcional);
- aplicar docstrings curtas e type hints.

**Benefício:** maior previsibilidade em evoluções futuras.

---

## 2) Pontos de melhoria em UX/UI

### 2.1 Fluxo da jornada do usuário
**Achado:** cadastro, upload, análise e validação aparecem no mesmo fluxo sem hierarquia visual forte.

**Sugestão:** estruturar em etapas numeradas:
1. Cadastro
2. Upload do artigo
3. Análise
4. Download do relatório
5. Verificação de autenticidade

**Benefício:** menor carga cognitiva e menor taxa de abandono.

### 2.2 Clareza do resultado
**Achado:** “probabilidade de virar referência” pode ser interpretada como predição científica robusta.

**Sugestão:**
- trocar por “Índice de potencial de destaque (experimental)”;
- incluir tooltip “como calculamos”;
- exibir intervalo qualitativo + fatores de impacto (positivo/negativo).

**Benefício:** melhor compreensão e transparência.

### 2.3 Feedbacks e estados
**Achado:** falta feedback visual de progresso nas chamadas longas.

**Sugestão:**
- usar `st.spinner` e barra de progresso;
- mensagens de erro acionáveis (ex.: “API indisponível, tente novamente em 30s”);
- estado vazio explicativo quando não houver palavras-chave.

**Benefício:** usuário sabe o que está acontecendo e reduz frustração.

### 2.4 Hierarquia visual e consistência
**Achado:** excesso de texto corrido em alguns blocos e mistura de estilos.

**Sugestão:**
- padronizar títulos/subtítulos;
- agrupar resultados em `st.container()` com cartões/seções;
- destacar KPIs principais no topo (tema, índice, nº de artigos analisados).

**Benefício:** leitura mais rápida e profissional.

### 2.5 Acessibilidade
**Achado:** não há indicação de práticas de acessibilidade.

**Sugestão:**
- garantir contraste adequado;
- evitar comunicar somente por cor;
- fornecer rótulos claros nos inputs e textos alternativos quando aplicável.

**Benefício:** inclusão e conformidade com boas práticas de UX.

---

## 3) Backlog priorizado (rápido → estrutural)

### Sprint curta (alto impacto)
1. Adicionar `timeout` + tratamento de erro em APIs.
2. Substituir probabilidade da NN por score heurístico explícito.
3. Reorganizar tela em etapas com `st.expander`/containers.
4. Melhorar mensagens de erro e loading com `st.spinner`.

### Sprint média
1. Modularizar `app.py` em camadas.
2. Introduzir cache para consultas externas.
3. Criar testes unitários essenciais.

### Sprint de maturidade
1. Implementar política de privacidade/LGPD.
2. Definir design system leve (tipografia, espaçamento, cores).
3. Evoluir score com dados reais e validação estatística.

---

## 4) Métricas recomendadas para acompanhar evolução
- **UX:** taxa de conclusão do fluxo (cadastro → relatório), tempo médio para resultado, taxa de erro por etapa.
- **Qualidade técnica:** cobertura de testes, falhas por deploy, tempo de resposta das integrações.
- **Produto:** downloads de relatório, retorno de usuários, taxa de sucesso na verificação.

---

## Conclusão
A base atual é promissora, mas para elevar a confiança do usuário e a escalabilidade técnica, o foco inicial deve ser: robustez de integração, transparência do score e melhoria do fluxo UX em etapas. Depois disso, modularização e testes darão sustentação ao crescimento do produto.
