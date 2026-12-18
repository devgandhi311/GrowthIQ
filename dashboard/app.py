"""GrowthIQ: an interactive, artifact-backed data science portfolio."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dashboard.ui import GREEN, ORANGE, COLORS, setup, table, model, header, section, note, metrics, chart, bars, details, download

st.set_page_config(page_title='GrowthIQ · Growth Intelligence', page_icon='◈', layout='wide')
setup()

def overview():
    header('01 / EXECUTIVE VIEW', 'The growth picture.', 'From historical transactions to customer decisions. Explore the signals behind revenue, retention and product experience.', 'ONLINE RETAIL II · DEC 2009–DEC 2011  /  FLIPKART PRODUCT CATALOG · SEPARATE DATASET')
    sales, products = table('reports/eda/sales_overview.csv'), table('reports/eda/product_overview.csv')
    if not sales.empty:
        s = sales.iloc[0]
        metrics([('Historical gross sales', f'£{s.gross_sales / 1e6:.2f}M', 'All recorded sales, including flagged duplicate records.'), ('Known customers', f'{s.known_customers:,.0f}'), ('Orders', f'{s.total_orders:,.0f}'), ('Priced catalog listings', f'{products.iloc[0].total_products:,.0f}' if not products.empty else 'Unavailable', 'Separate Flipkart catalog; not linked to retail transactions.')])
    monthly = table('reports/eda/monthly_sales.csv')
    if not monthly.empty:
        monthly['month'] = pd.to_datetime(monthly.month)
        section('Revenue over time', 'Hover for monthly detail. The range applies to this trend and its accompanying summary only.')
        include_partial = st.checkbox('Include the partial final month (December 2011)', value=False)
        trend = monthly if include_partial else monthly[monthly.month < monthly.month.max()]
        options = trend.month.dt.strftime('%b %Y').tolist()
        selected = st.select_slider('Monthly reporting window', options=options, value=(options[0], options[-1]))
        visible = trend.loc[trend.month.dt.strftime('%b %Y').isin(options[options.index(selected[0]):options.index(selected[1])+1])].copy()
        left, right = st.columns([3, 1])
        with left:
            chart(alt.Chart(visible).mark_area(line={'color': GREEN, 'strokeWidth': 2.5}, color='#d8e5d3').encode(x=alt.X('month:T', title=None, axis=alt.Axis(format='%b %Y', tickCount=6)), y=alt.Y('gross_sales:Q', title='Gross sales (£)', axis=alt.Axis(format='~s')), tooltip=[alt.Tooltip('month:T', title='Month', format='%b %Y'), alt.Tooltip('gross_sales:Q', title='Gross sales (£)', format=',.0f'), 'orders:Q', 'known_customers:Q']))
        with right:
            st.metric('Selected period sales', f'£{visible.gross_sales.sum()/1e6:.2f}M')
            st.metric('Selected period orders', f'{visible.orders.sum():,}')
            if len(visible)>1:
                st.metric('Last month vs previous', f'{visible.gross_sales.iloc[-1]/visible.gross_sales.iloc[-2]-1:+.1%}')
            st.caption('Top cards cover all history. Monthly distinct customer counts cannot be summed.')
        country = table('reports/eda/country_analysis.csv')
        l, r = st.columns([1.25, 1])
        with l:
            section('Where revenue comes from', 'Full-history gross sales by country · GBP')
            exclude = st.checkbox('Explore countries outside the UK', value=False)
            if not country.empty:
                bars((country[country.country!='United Kingdom'] if exclude else country).head(8), 'country', 'gross_sales', 'Gross sales (£)')
        with r:
            section('Order activity', 'Orders in the selected monthly window')
            chart(alt.Chart(visible).mark_bar(color=GREEN, opacity=.8).encode(x=alt.X('month:T', title=None, axis=alt.Axis(format='%b %Y', tickCount=5)), y=alt.Y('orders:Q', title='Orders'), tooltip=['month:T', 'orders:Q']))
        if not country.empty:
            uk = country.loc[country.country=='United Kingdom', 'gross_sales'].sum()/country.gross_sales.sum()
            note('A concentration worth investigating', f'The UK contributes {uk:.1%} of historical country-level sales. Geographic concentration provides a starting point for market diversification analysis; it does not establish that expansion will succeed.')
        details(visible, 'monthly_sales_filtered.csv')
    cohort = table('reports/eda/cohort_retention.csv')
    if not cohort.empty:
        section('Do customers come back?', 'Monthly cohort retention · percentage of the original cohort purchasing in a later month')
        horizon = st.slider('Months since first purchase', 3, 23, 12)
        long = cohort.melt('cohort_month', var_name='age', value_name='retention').dropna()
        long['age'] = long.age.astype(int)
        chart(alt.Chart(long[long.age<=horizon]).mark_rect().encode(x=alt.X('age:O', title='Months since first purchase', sort=list(range(horizon+1))), y=alt.Y('cohort_month:O', title='First purchase cohort'), color=alt.Color('retention:Q', title='Retention (%)', scale=alt.Scale(domain=[0,100], range=['#f0f3e9', '#136347'])), tooltip=['cohort_month:N', 'age:O', alt.Tooltip('retention:Q', format='.1f', title='Retention (%)')]), height=460)
        st.caption('Blank cells are unobserved follow-up, not zero retention. Cohort report excludes the incomplete final month. Month 0 is 100% by definition.')
    with st.expander('Data sources & interpretation'):
        st.markdown('**Online Retail II** supplies transactions, customer models and revenue forecasts. **Flipkart** supplies a separate product catalog and review corpus. **Hillstrom** supplies randomized email campaign observations. These datasets are not joined into a single customer journey. All results are historical portfolio analyses.')
        duplicate = table('reports/eda/duplicate_sensitivity.csv')
        if not duplicate.empty:
            d = duplicate.iloc[0]
            st.write(f'Flagged duplicates account for £{d.sales_difference:,.0f} of gross sales ({d.sales_difference/d.original_gross_sales:.1%}). Customer features and forecasting exclude flagged duplicates, so their totals differ from overview sales. Gross sales are not net revenue or profit.')

def customers():
    header('02 / CUSTOMER INTELLIGENCE', 'Understand who returns.', 'Connect segmentation, inactivity risk and predicted spending to explore retention priorities.', 'ONLINE RETAIL II · HISTORICAL TEST SNAPSHOT · SEPTEMBER 2011')
    profiles = table('reports/segmentation/cluster_profiles.csv')
    if not profiles.empty:
        section('Two distinct customer profiles', 'Clusters are descriptive groups, not fixed personas or causal explanations.')
        for col, (_, p) in zip(st.columns(len(profiles)), profiles.iterrows()):
            with col:
                note(f'Cluster {int(p.cluster)} · {int(p.customers):,} customers', f'{p.customer_share_pct:.1f}% of customers · {p.spending_share_pct:.1f}% of historical spending. Median recency {p.median_recency:.0f} days, frequency {p.median_frequency:.0f} orders, monetary value £{p.median_monetary:,.0f}.')
        details(profiles, 'cluster_profiles.csv')
    churn, clv, survival = table('reports/churn/customer_risk_ranking.parquet'), table('reports/clv/customer_clv_predictions.parquet'), table('reports/survival/test_survival_predictions.parquet')
    if churn.empty:
        return
    keys = ['customer_id','snapshot_date']
    for df in [churn, clv, survival]:
        if not df.empty:
            df['customer_id'] = df.customer_id.astype(str)
            df['snapshot_date'] = pd.to_datetime(df.snapshot_date)
    joined = churn.copy()
    for df in [clv, survival]:
        if not df.empty:
            joined = joined.merge(df, on=keys, how='left', validate='one_to_one')
    required = ['predicted_spending_90d','no_purchase_probability_90d']
    coverage = joined.dropna(subset=required).shape[0] if all(c in joined for c in required) else 0
    st.caption(f'{len(joined):,} risk records · {coverage:,} have both spending and survival predictions. Missing outputs remain missing.')
    risk = table('reports/churn/customer_risk_summary.csv')
    a,b = st.columns([1,1.6])
    with a:
        section('The risk landscape')
        if not risk.empty:
            bars(risk,'risk_category','customers','Customers')
    with b:
        section('Risk meets value', 'Each point is a customer. Spending is an estimate with substantial downward bias.')
        if 'predicted_spending_90d' in joined:
            chart(alt.Chart(joined).mark_circle(opacity=.4,size=32).encode(x=alt.X('churn_probability:Q',title='90-day inactivity probability',axis=alt.Axis(format='.0%')),y=alt.Y('predicted_spending_90d:Q',title='Predicted 90-day spending (£)',scale=alt.Scale(type='symlog')),color=alt.Color('risk_category:N',scale=alt.Scale(range=COLORS)),tooltip=['customer_id:N','risk_category:N',alt.Tooltip('churn_probability:Q',format='.1%'),alt.Tooltip('predicted_spending_90d:Q',format=',.2f')]))
    section('Explore a customer')
    selected_risks = st.multiselect('Risk categories',sorted(joined.risk_category.dropna().unique()),default=sorted(joined.risk_category.dropna().unique()))
    candidates = joined[joined.risk_category.isin(selected_risks)]
    if candidates.empty:
        st.info('Choose at least one risk category to explore customers.')
    else:
        cid = st.selectbox('Select customer',sorted(candidates.customer_id.unique()))
        records = candidates[candidates.customer_id==cid]
        snapshot = st.selectbox('Snapshot date',sorted(records.snapshot_date.unique()),format_func=lambda d:pd.Timestamp(d).strftime('%d %b %Y'))
        person = records[records.snapshot_date==snapshot].iloc[0]
        spend = person.get('predicted_spending_90d',np.nan)
        metrics([('90-day inactivity score',f'{person.churn_probability:.1%}'),('Predicted 90-day spending',f'£{spend:,.2f}' if pd.notna(spend) else 'Unavailable'),('Risk category',str(person.risk_category))])
        probs = [person.get(f'no_purchase_probability_{d}d',np.nan) for d in [30,60,90]]
        if all(pd.notna(probs)):
            curve = pd.DataFrame({'Days':[0,30,60,90],'Probability':[1.,*probs]})
            section('Probability of no next purchase','Survival means no purchase has yet occurred after the snapshot; it does not mean customer retention.')
            chart(alt.Chart(curve).mark_line(point=True,color=GREEN).encode(x='Days:Q',y=alt.Y('Probability:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='.0%')),tooltip=['Days:Q',alt.Tooltip('Probability:Q',format='.1%')]),height=230)
    download(candidates,'customer_risk_filtered.csv')
    importance = table('reports/churn/shap_importance.csv')
    if not importance.empty:
        section('What drives model predictions?','Mean absolute SHAP value · global importance measures magnitude, not direction or causality.')
        bars(importance.head(10),'feature','mean_absolute_shap','Mean |SHAP value|')
    note('Use spending estimates carefully','The customer value model underestimates total 90-day test spending by 44.4%. Risk scores estimate 90-day inactivity, not permanent churn. Retention actions require a separate experiment to establish impact.')

def forecasting():
    header('03 / REVENUE FORECASTING','A view of what follows.','Inspect the daily forecast, its weekly structure and how a simple baseline performs.','HISTORICAL FORECAST · 01–28 DECEMBER 2011 · GBP')
    forecast, performance = table('reports/forecasting/revenue_forecast.csv'),table('reports/forecasting/test_metrics.csv')
    if forecast.empty:
        return
    forecast['date']=pd.to_datetime(forecast.date)
    forecast['cumulative_revenue']=forecast.predicted_revenue.cumsum()
    metrics([('28-day forecast',f'£{forecast.predicted_revenue.sum():,.0f}'),('Daily forecast average',f'£{forecast.predicted_revenue.mean():,.0f}'),('Test WAPE',f'{performance.iloc[0].wape_pct:.1f}%' if not performance.empty else 'Unavailable'),('Test MAE',f'£{performance.iloc[0].mae:,.0f}' if not performance.empty else 'Unavailable')])
    mode=st.radio('Forecast view',['Daily revenue','Cumulative revenue'],horizontal=True)
    column='predicted_revenue' if mode=='Daily revenue' else 'cumulative_revenue'
    section(mode,'Point forecasts from the selected weekday-average baseline. Prediction intervals are not available.')
    chart(alt.Chart(forecast).mark_line(color=GREEN,point=True,strokeWidth=2.5).encode(x=alt.X('date:T',title=None),y=alt.Y(f'{column}:Q',title='Forecast revenue (£)',axis=alt.Axis(format='~s')),tooltip=[alt.Tooltip('date:T',format='%d %b %Y'),alt.Tooltip(f'{column}:Q',format=',.2f')]))
    left,right=st.columns(2)
    with left:
        section('The weekday pattern')
        week=forecast.assign(weekday=forecast.date.dt.day_name()).groupby('weekday',as_index=False).predicted_revenue.mean()
        chart(alt.Chart(week).mark_bar(color=GREEN).encode(x=alt.X('weekday:N',sort=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],title=None),y=alt.Y('predicted_revenue:Q',title='Mean forecast (£)'),tooltip=['weekday:N',alt.Tooltip('predicted_revenue:Q',format=',.2f')]))
    with right:
        section('Baseline selection','Validation errors · lower is better. These are not the final test errors.')
        comparison=table('reports/forecasting/model_comparison.csv')
        if not comparison.empty:
            bars(comparison,'model','wape_pct','Validation WAPE (%)')
    note('Simple baselines are part of the story','This report forecasts gross sales with a weekday-average model. The final test WAPE is 29.1%; validation and test cover different time windows. No daily actuals are shown because the saved forecast artifact contains predictions only.')
    details(forecast,'revenue_forecast.csv')

def sentiment():
    header('04 / SENTIMENT ANALYSIS','Listen beyond the rating.','Explore review sentiment, inspect class-level performance and try the text classification model.','FLIPKART REVIEWS · TF-IDF + LOGISTIC REGRESSION · HISTORICAL HOLDOUT')
    distribution, performance=table('reports/eda/sentiment_analysis.csv'),table('reports/sentiment/sentiment_metrics.csv')
    left,right=st.columns(2)
    with left:
        section('The review mix')
        if not distribution.empty:
            bars(distribution,'sentiment','review_count','Reviews')
            st.caption(f'{distribution.review_count.sum():,.0f} reviews in the descriptive report. Positive reviews dominate this corpus.')
    with right:
        section('Performance across classes','Holdout metrics · class imbalance makes accuracy alone insufficient.')
        if not performance.empty:
            classes=performance[performance.field.isin(['negative','neutral','positive'])]
            long=classes.melt('field',value_vars=['precision','recall','f1-score'],var_name='Metric',value_name='Score')
            chart(alt.Chart(long).mark_bar().encode(x=alt.X('field:N',title=None),xOffset='Metric:N',y=alt.Y('Score:Q',scale=alt.Scale(domain=[0,1]),title='Score'),color=alt.Color('Metric:N',scale=alt.Scale(range=COLORS)),tooltip=['field:N','Metric:N',alt.Tooltip('Score:Q',format='.3f')]))
    section('Try a review','Predictions are generated locally from the saved model.')
    with st.form('review_form'):
        review=st.text_area('Enter a product review',placeholder='The fabric feels great and the fit is exactly what I expected.',height=120)
        submitted=st.form_submit_button('Analyze Sentiment',type='primary')
    if submitted:
        if not review.strip():
            st.warning('Enter a review first.')
        else:
            try:
                classifier=model('models/sentiment/sentiment_model.joblib')
                label=str(classifier.predict([review])[0])
                st.success(f'Predicted sentiment: {label.title()}')
                if hasattr(classifier,'predict_proba'):
                    scores=pd.DataFrame({'sentiment':classifier.classes_,'score':classifier.predict_proba([review])[0]})
                    bars(scores,'sentiment','score','Model class score (uncalibrated)',percent=True)
                    st.caption('Scores express model confidence, not validated probabilities of customer satisfaction.')
            except (FileNotFoundError,OSError,ValueError,ImportError) as exc:
                st.warning(f'Saved sentiment model unavailable ({type(exc).__name__}). Reports remain available.')
    note('A useful result includes its weak spots','Neutral reviews are harder to identify than positive or negative ones. The model learns the dataset’s supplied sentiment labels; independent human annotation quality is not established here. Test metrics measure agreement with these labels, not verified customer intent.')
    if not performance.empty:
        details(performance,'sentiment_metrics.csv')
    with st.expander('How the model works'):
        st.write('Review text is converted to TF-IDF features and classified with logistic regression. Precision measures reliability of predicted classes; recall measures how much of a class is found; F1 is their harmonic mean. See src/sentiment/train_sentiment.py for preprocessing and split details.')

def recommendations():
    header('05 / PRODUCT RECOMMENDATIONS','Find the next good fit.','Search the catalog and inspect recommendations based on shared product language.','FLIPKART PRODUCT CATALOG · CONTENT-BASED RETRIEVAL · PRICES IN INR')
    try:
        artifact=model('models/recommendations/product_recommender.joblib')
    except (FileNotFoundError,OSError,ValueError,ImportError) as exc:
        st.warning(f'Recommender artifact unavailable ({type(exc).__name__}). Generate it with src/recommendations/product_recommender.py.')
        return
    from src.recommendations.product_recommender import recommend
    products=artifact['products']
    metrics([('Indexed products',f'{len(products):,}'),('Retrieval method','TF-IDF'),('Similarity metric','Cosine')])
    left,right=st.columns([3,1])
    with left:
        query=st.text_input('Search product name',value='shirt')
    with right:
        count=st.slider('Recommendations',3,10,5)
    matches=products[products.product_name.str.contains(query.strip(),case=False,regex=False,na=False)].head(100)
    if matches.empty:
        st.info('No matching products found. Try a shorter name, such as shirt, watch or shoes.')
        return
    st.caption('Showing up to 100 matching products. Refine the search to narrow the list.')
    names=matches.set_index('pid').product_name
    selected=st.selectbox('Select product',names.index.tolist(),format_func=lambda pid:f'{names.loc[pid]} · {pid}')
    product=products[products.pid==selected].iloc[0]
    note('Selected product',f'{product.product_name} · {product.brand or "Brand unavailable"} · ₹{product.discounted_price:,.0f}')
    # Show useful initial results, and keep the action available for an explicit refresh.
    st.button('Get Recommendations',type='primary')
    result=recommend(selected,top_k=count,artifact=artifact)
    if result.empty:
        st.info('No alternative products are available.')
    else:
        result.insert(0,'rank',range(1,len(result)+1))
        section('Similar products','Cosine similarity measures text resemblance. It is not purchase likelihood or measured recommendation quality.')
        result['display_name']=result['rank'].astype(str)+'. '+result.product_name.str.slice(0,65)
        bars(result,'display_name','similarity','Cosine similarity')
        st.dataframe(result.drop(columns='display_name'),hide_index=True,width='stretch',column_config={'discounted_price':st.column_config.NumberColumn('Price (INR)',format='₹%.0f'),'similarity':st.column_config.NumberColumn('Cosine similarity',format='%.3f')})
        download(result.drop(columns='display_name'),'product_recommendations.csv')
    with st.expander('Retrieval design & evaluation limits'):
        st.write('Name, brand, category and description form TF-IDF features (unigrams and bigrams). Nearest neighbors use cosine distance; the selected item is excluded. User interaction data, offline ranking evaluation and online conversion experiments are not available. Missing ratings remain missing.')

def marketing():
    header('06 / MARKETING INTELLIGENCE','Measure the incremental effect.','Compare randomized campaign outcomes before exploring offline personalization policies.','HILLSTROM EMAIL EXPERIMENT · HISTORICAL OBSERVATIONS · CONVERSION = PURCHASE')
    campaigns=table('reports/eda/campaign_performance.csv')
    if not campaigns.empty:
        metrics([('Experiment participants',f'{campaigns.customers.sum():,}'),('Purchases observed',f'{campaigns.total_conversions.sum():,.0f}'),('Experimental arms',str(len(campaigns)))])
        left,right=st.columns(2)
        with left:
            section('Conversion by experimental arm','Rates are percentages; sample sizes are available in the source table.')
            bars(campaigns,'segment','conversion_rate','Observed conversion (%)')
        with right:
            section('Visits by experimental arm')
            bars(campaigns,'segment','visit_rate','Observed visit rate (%)')
        details(campaigns,'campaign_performance.csv')
    tests=table('reports/statistical_analysis/campaign_hypothesis_tests.csv')
    if not tests.empty:
        section('Treatment effects with uncertainty','Email campaign versus no email. Error bars show reported 95% confidence intervals.')
        outcomes=tests.metric.unique().tolist()
        metric=st.selectbox('Experiment outcome',outcomes,index=outcomes.index('conversion'))
        effects=tests[tests.metric==metric].copy()
        factor=100 if metric in ['conversion','visit'] else 1
        for col in ['effect','ci_lower','ci_upper']:
            effects[col]*=factor
        unit='percentage points' if factor==100 else 'spending units per participant'
        base=alt.Chart(effects).encode(y=alt.Y('campaign:N',title=None))
        interval=base.mark_rule(color=GREEN,strokeWidth=3).encode(x=alt.X('ci_lower:Q',title=f'Treatment effect ({unit})'),x2='ci_upper:Q')
        points=base.mark_point(color=ORANGE,filled=True,size=90).encode(x='effect:Q',tooltip=['campaign:N',alt.Tooltip('effect:Q',format='.3f'),alt.Tooltip('ci_lower:Q',format='.3f'),alt.Tooltip('ci_upper:Q',format='.3f'),alt.Tooltip('adjusted_p_value:Q',format='.2e'),'treatment_size:Q','control_size:Q'])
        zero=alt.Chart(pd.DataFrame({'zero':[0]})).mark_rule(color='#809080',strokeDash=[4,4]).encode(x='zero:Q')
        chart(interval+points+zero,height=200)
        st.caption('Reported p-values use Holm adjustment across tested outcomes. Confidence intervals are pointwise, not multiplicity-adjusted.')
        details(tests,'campaign_hypothesis_tests.csv')
    policies=table('reports/uplift/uplift_policy_comparison.csv')
    if not policies.empty:
        section('Personalization: the offline estimate','Held-out randomized observations. These estimates are not guaranteed future outcomes.')
        bars(policies,'policy','estimated_conversion_rate','Estimated conversion rate',percent=True)
        audience=st.slider('Illustrative future audience size',1000,100000,10000,step=1000)
        projection=policies[['policy','estimated_conversion_rate','matching_customers']].copy()
        projection['illustrative_purchases']=projection.estimated_conversion_rate*audience
        st.dataframe(projection,hide_index=True,width='stretch')
        st.caption('Illustration only: audience × historical estimated conversion. No uncertainty, campaign cost, profit or distribution shift is modeled.')
        note('The experiment and policy answer different questions','Campaign effects compare randomized treatment arms. The personalized policy is evaluated offline with inverse propensity weighting on matching observations. Its difference from the fixed policy is not statistically established. A prospective experiment is needed before rollout.')
        download(policies,'uplift_policy_comparison.csv')

def model_lab():
    header('07 / MODEL LAB','Show the evidence.','Inspect validation, decision thresholds and the limitations behind each result.','LOCAL ARTIFACTS · VALIDATION AND TEST RESULTS ARE REPORTED SEPARATELY')
    tabs=st.tabs(['Churn diagnostics','Model comparisons','Customer value','Data & methodology'])
    with tabs[0]:
        pred=table('reports/churn/churn_predictions.parquet')
        if not pred.empty:
            from sklearn.metrics import confusion_matrix,precision_score,recall_score,precision_recall_curve,roc_curve,roc_auc_score
            from sklearn.calibration import calibration_curve
            saved=table('reports/churn/test_metrics.csv')
            default_threshold=float(saved.iloc[0].threshold) if not saved.empty else .5
            threshold=st.slider('Inactivity decision threshold',.05,.95,default_threshold,.001,format='%.3f')
            truth,score=pred.inactive_90d,pred.churn_probability
            decision=score>=threshold
            metrics([('Flagged customers',f'{decision.sum():,}'),('Precision',f'{precision_score(truth,decision,zero_division=0):.1%}'),('Recall',f'{recall_score(truth,decision,zero_division=0):.1%}'),('Test prevalence',f'{truth.mean():.1%}')])
            st.caption('Interactive threshold is illustrative; saved metrics use the validation-selected threshold (.41356). These are held-out historical outcomes, not a threshold optimization recommendation.')
            left,right=st.columns(2)
            with left:
                section('Precision–recall trade-off')
                precision,recall,_=precision_recall_curve(truth,score)
                curve=pd.DataFrame({'Recall':recall,'Precision':precision})
                chart(alt.Chart(curve).mark_line(color=GREEN).encode(x=alt.X('Recall:Q',scale=alt.Scale(domain=[0,1])),y=alt.Y('Precision:Q',scale=alt.Scale(domain=[0,1])),order='Recall:Q',tooltip=[alt.Tooltip('Recall:Q',format='.3f'),alt.Tooltip('Precision:Q',format='.3f')]))
            with right:
                section('Confusion matrix at selected threshold')
                cm=confusion_matrix(truth,decision,labels=[0,1])
                cells=pd.DataFrame([{'Actual':['Active','Inactive'][i],'Predicted':['Active','Inactive'][j],'Customers':int(cm[i,j])} for i in range(2) for j in range(2)])
                base=alt.Chart(cells).encode(x='Predicted:N',y='Actual:N')
                chart(base.mark_rect().encode(color=alt.Color('Customers:Q',scale=alt.Scale(range=['#e4ecdb',GREEN])),tooltip=['Actual:N','Predicted:N','Customers:Q'])+base.mark_text(fontSize=22).encode(text='Customers:Q',color=alt.condition(alt.datum.Customers>int(cm.max())*.55,alt.value('white'),alt.value('#20382b'))))
            section('ROC curve',f'Held-out AUC {roc_auc_score(truth,score):.3f} · the diagonal represents random ranking.')
            false_positive,true_positive,_=roc_curve(truth,score)
            roc=pd.DataFrame({'False positive rate':false_positive,'True positive rate':true_positive})
            reference=alt.Chart(pd.DataFrame({'x':[0.,1.],'y':[0.,1.]})).mark_line(strokeDash=[4,4],color='#899888').encode(x='x:Q',y='y:Q')
            chart(alt.Chart(roc).mark_line(color=GREEN,strokeWidth=2).encode(x=alt.X('False positive rate:Q',scale=alt.Scale(domain=[0,1])),y=alt.Y('True positive rate:Q',scale=alt.Scale(domain=[0,1])),order='False positive rate:Q',tooltip=[alt.Tooltip('False positive rate:Q',format='.3f'),alt.Tooltip('True positive rate:Q',format='.3f')])+reference,height=260)
            left,right=st.columns(2)
            with left:
                section('Calibration on the test set')
                actual,predicted=calibration_curve(truth,score,n_bins=10,strategy='uniform')
                cal=pd.DataFrame({'Predicted':predicted,'Observed':actual})
                diag=alt.Chart(pd.DataFrame({'Predicted':[0.,1.],'Observed':[0.,1.]})).mark_line(color='#899888',strokeDash=[4,4]).encode(x='Predicted:Q',y='Observed:Q')
                chart(alt.Chart(cal).mark_line(color=GREEN,point=True).encode(x=alt.X('Predicted:Q',title='Mean predicted probability',scale=alt.Scale(domain=[0,1])),y=alt.Y('Observed:Q',title='Observed inactivity rate',scale=alt.Scale(domain=[0,1])),tooltip=['Predicted:Q','Observed:Q'])+diag)
            with right:
                section('Lift from prioritizing risk')
                lift=table('reports/churn/churn_lift_analysis.csv')
                if not lift.empty:
                    chart(alt.Chart(lift).mark_line(color=ORANGE,point=True).encode(x=alt.X('targeted_pct:Q',title='Highest-risk customers targeted (%)'),y=alt.Y('lift:Q',title='Lift over random targeting'),tooltip=['targeted_pct:Q','lift:Q','customers:Q']))
            st.caption('Lift measures concentration of observed inactivity, not response to a retention campaign.')
        test=table('reports/churn/test_metrics.csv')
        if not test.empty:
            details(test,'churn_test_metrics.csv')
    with tabs[1]:
        task=st.selectbox('Compare a modeling task',['Churn classification','90-day spending','Segmentation'])
        paths={'Churn classification':'reports/churn/model_comparison.csv','90-day spending':'reports/clv/clv_model_comparison.csv','Segmentation':'reports/segmentation/algorithm_comparison.csv'}
        comparison=table(paths[task])
        if not comparison.empty:
            if task=='Segmentation':
                section('Cluster quality by algorithm and k','Development-snapshot comparisons. Higher silhouette is better; also consider cluster size and interpretation.')
                chart(alt.Chart(comparison).mark_line(point=True).encode(x=alt.X('k:O',title='Requested clusters'),y=alt.Y('silhouette_score:Q',title='Silhouette score'),color=alt.Color('algorithm:N',scale=alt.Scale(range=COLORS)),tooltip=['algorithm:N','k:O','silhouette_score:Q','smallest_cluster_pct:Q']))
            else:
                available=['average_precision','roc_auc','brier_score','f1_score'] if task=='Churn classification' else ['rmse','mae','wape_pct','revenue_bias_pct']
                chosen=st.selectbox('Comparison metric',available)
                section('Validation model comparison','Selection uses validation data. Final holdout results are reported separately.')
                bars(comparison,'model',chosen,chosen.replace('_',' ').title())
                st.caption('Higher AP, ROC AUC and F1 are better; lower Brier, MAE, RMSE and WAPE are better. Revenue bias is best near zero.')
            details(comparison,'model_comparison_selected.csv')
        section('Probability calibration comparison','Test diagnostic: sigmoid calibration did not improve Brier score. Original probabilities were retained.')
        calibration=table('reports/churn/calibration_comparison.csv')
        if not calibration.empty:
            st.dataframe(calibration,hide_index=True,width='stretch')
    with tabs[2]:
        clv,performance=table('reports/clv/customer_clv_predictions.parquet'),table('reports/clv/clv_test_metrics.csv')
        if not performance.empty:
            p=performance.iloc[0]
            metrics([('Test RMSE',f'£{p.rmse:,.0f}'),('Test R²',f'{p.r2_score:.3f}'),('Test revenue bias',f'{p.revenue_bias_pct:+.1f}%')])
        if not clv.empty:
            section('Predicted versus actual 90-day spending','Symmetric logarithmic axes preserve zero spending and reveal large outliers.')
            chart(alt.Chart(clv).mark_circle(size=28,color=GREEN,opacity=.35).encode(x=alt.X('future_spending_90d:Q',title='Actual spending (£)',scale=alt.Scale(type='symlog')),y=alt.Y('predicted_spending_90d:Q',title='Predicted spending (£)',scale=alt.Scale(type='symlog')),tooltip=['customer_id:N',alt.Tooltip('future_spending_90d:Q',format=',.2f'),alt.Tooltip('predicted_spending_90d:Q',format=',.2f')]))
            note('A finite horizon, not lifetime value','This model predicts spending over the next 90 days. Total test spending is underpredicted by 44.4%, limiting its use for budgets and customer valuation. Validate ranking before targeting decisions.')
            download(clv,'customer_value_predictions.csv')
    with tabs[3]:
        section('Temporal validation protocol','Customer snapshots and outcome windows from the saved feature artifact.')
        features=table('data/features/customer_features.parquet')
        if not features.empty:
            for date_column in ['snapshot_date','label_end']:
                features[date_column]=pd.to_datetime(features[date_column])
            split_summary=features.groupby('split').agg(
                customer_snapshots=('customer_id','size'),
                first_snapshot=('snapshot_date','min'),
                last_snapshot=('snapshot_date','max'),
                latest_outcome_end=('label_end','max'),
            ).reindex(['train','validation','test']).reset_index()
            display_summary=split_summary.copy()
            for date_column in ['first_snapshot','last_snapshot','latest_outcome_end']:
                display_summary[date_column]=display_summary[date_column].dt.strftime('%Y-%m-%d')
            st.dataframe(display_summary,hide_index=True,width='stretch')
            summary=split_summary.set_index('split')
            safe_windows=(summary.loc['train','latest_outcome_end']<=summary.loc['validation','first_snapshot']
                          and summary.loc['validation','latest_outcome_end']<=summary.loc['test','first_snapshot'])
            if safe_windows:
                st.success('Outcome windows do not cross the next split boundary in this artifact.')
            else:
                st.warning('Outcome windows overlap a split boundary. Inspect the feature artifact before trusting evaluation.')
            st.caption('Rows count customer snapshots, not unique people. The same customer can intentionally recur across time; these splits are temporal, not customer-disjoint. Churn and spending model preparation also check these outcome-window boundaries. Sentiment uses a separate product-group holdout; campaigns use randomized treatment observations.')
        else:
            st.info('Generate the customer feature artifact to inspect temporal split dates and counts.')
        section('From raw records to decisions')
        st.markdown('**01 · Audit** → missingness, duplicates and transaction types.\n\n**02 · Engineer** → customer snapshots, RFM signals and future outcome windows.\n\n**03 · Validate** → compare baselines on historical development and validation splits.\n\n**04 · Test** → inspect holdout calibration, lift, bias and class-level failures.\n\n**05 · Communicate** → expose assumptions and propose experiments before rollout.')
        dataset=st.selectbox('Inspect data quality',['transactions','products','reviews','experiments'])
        quality=table(f'reports/data_quality/{dataset}_quality.csv')
        if not quality.empty:
            section('Missingness by field','Raw-data audit; preprocessing changes the model-ready population.')
            bars(quality,'field','missing_percentage','Missing values (%)')
            details(quality,f'{dataset}_quality.csv')
        st.markdown('**Artifact traceability:** reports come from `reports/`; inference artifacts from `models/`. No model trains at dashboard startup. Inspect `src/` for training, split logic and transformations.\n\n**Scope:** historical offline analysis, without production monitoring, live customer integration or prospective campaign validation. Predictive accuracy alone does not establish business impact.')

with st.sidebar:
    st.markdown('<div class="brand">Growth<b>IQ</b><span style="font-size:.8rem;float:right;margin-top:.65rem">◈</span></div><div class="brand-sub">CUSTOMER GROWTH & RETENTION<br>Data science portfolio / research workspace</div>',unsafe_allow_html=True)
    page=st.radio('Navigation',['Overview','Customer Intelligence','Revenue Forecasting','Sentiment Analysis','Product Recommendations','Marketing Intelligence','Model Lab'])
    st.divider()
    st.caption('THREE DATASETS. ONE WORKSPACE.')
    st.caption('Online Retail II · transactions\n\nFlipkart · products & reviews\n\nHillstrom · email experiment')
    st.divider()
    st.caption('HISTORICAL ANALYSIS\n\nSaved models and reports. Results describe the supplied datasets, not live business performance.')
PAGES={'Overview':overview,'Customer Intelligence':customers,'Revenue Forecasting':forecasting,'Sentiment Analysis':sentiment,'Product Recommendations':recommendations,'Marketing Intelligence':marketing,'Model Lab':model_lab}
PAGES[page]()
st.divider()
st.caption('GrowthIQ / Evidence-led customer intelligence · Historical portfolio analysis · Source artifacts available in each view')
