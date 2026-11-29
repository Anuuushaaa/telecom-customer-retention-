"""Read-only Streamlit views of verified simulated monitoring reports."""
import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.monitoring_reports import load_monitoring_reports, SCENARIOS

COLORS = {'PASS':'#198F76','WARNING':'#EAB308','CRITICAL':'#DC2626','NOT_AVAILABLE':'#9CA3AF','DRIFTED':'#DC2626','STABLE':'#198F76'}


def fmt(value, percent=False):
    return 'N/A' if value is None else format(value, '.2%' if percent else '.4f')


def table(data):
    st.dataframe(pd.DataFrame(data), hide_index=True, width='stretch')


def render_overview(reports, health, scenarios):
    m = reports.manifest
    cols = st.columns(4)
    for col, label, value in zip(cols, ['Execution','Monitoring health','Scenarios','Duration (s)'], [m['execution_status'],m['monitoring_status'],len(scenarios),f"{m['duration_seconds']:.2f}"]):
        col.metric(label,value)
    st.caption(f"Completed UTC: {m['completed_at']} | Execution: {m['execution_id']}")
    st.write(f"Model: {m['model_info']['model_name']} v{m['model_info']['model_version']} | Threshold: {m['model_info']['classification_threshold']}")
    counts = pd.DataFrame(list(health['status_counts'].items()), columns=['status','count'])
    st.plotly_chart(px.bar(counts,x='status',y='count',color='status',color_discrete_map=COLORS),key='monitor_alert_counts',width='stretch')
    table(health['scenarios'])
    with st.expander('Execution metadata and alert thresholds'):
        st.json({k:v for k,v in m.items() if k!='files'})


def render_quality(quality):
    st.write('Overall quality:',quality['overall_status'])
    st.caption('Raw training reference and full validation cohort, before cleaning.')
    for name in ('reference','current'):
        q=quality[name]
        st.subheader(name.title())
        cols=st.columns(4)
        for col,label,key in zip(cols,['Rows','Invalid rows','Duplicate customer rows','Legitimate blank charges'],['total_rows','invalid_rows','duplicate_customer_rows','legitimate_blank_total_charges']):
            col.metric(label,q[key])
        table([{'column':k,**v} for k,v in q['missing_values'].items()])
        st.json({'issues':q['issue_counts'],'structural_errors':q['structural_errors']})


def render_feature(reports, scenarios, selected):
    rows=[{'scenario':s,'share':r['feature']['drifted_feature_share'],'status':r['feature']['status']} for s,r in scenarios.items()]
    fig=px.bar(rows,x='scenario',y='share',color='status',color_discrete_map=COLORS)
    for key in ('warning_threshold','critical_threshold'):
        fig.add_hline(y=scenarios[selected]['feature'][key],line_dash='dash',annotation_text=key.replace('_',' '))
    fig.update_yaxes(tickformat='.0%',range=[0,1])
    st.plotly_chart(fig,key='monitor_feature_share',width='stretch')
    details=reports.read_csv(f'drift/{selected}/feature_drift_details.csv')
    details=details.assign(score_ratio=details['drift_score']/details['drift_threshold']).sort_values('score_ratio')
    fig=px.bar(details,x='score_ratio',y='feature',color='status',orientation='h',color_discrete_map=COLORS,hover_data=['statistical_method','drift_score','drift_threshold'])
    fig.add_vline(x=1,line_dash='dash'); fig.update_layout(height=700)
    st.plotly_chart(fig,key='monitor_feature_details',width='stretch')
    st.caption('Score divided by its method-specific threshold; values at or above 1 indicate drift. Distances are not p-values.')
    table(details)


def render_prediction(reports, selected, prediction):
    st.write('Prediction drift:',prediction['prediction_status'],' | Target drift:',prediction['target_status'])
    rows=[]
    for key in ('mean_raw_churn_probability','mean_churn_probability','predicted_churn_rate','actual_churn_rate'):
        for cohort in ('reference','current'):
            rows.append({'metric':key,'cohort':cohort,'rate':prediction[f'{cohort}_statistics'][key]})
    fig=px.bar(rows,x='metric',y='rate',color='cohort',barmode='group'); fig.update_yaxes(tickformat='.0%')
    st.plotly_chart(fig,key='monitor_prediction_rates',width='stretch')
    table(reports.read_csv(f'drift/prediction_target/{selected}/prediction_drift_details.csv'))
    st.caption('Reference is the training cohort. Target drift requires observed labels.')


def render_performance(performance):
    st.write('Performance status:',performance['overall_status'])
    baseline,current=performance['baseline_metrics'],performance['current_metrics']
    cols=st.columns(4)
    for col,key in zip(cols,['roc_auc','recall','f1','brier_score']):
        a,b=baseline[key],current[key]
        col.metric(key.replace('_',' ').upper(),fmt(b),None if a is None or b is None else f'{b-a:+.4f}',delta_color='inverse' if key=='brier_score' else 'normal')
    table(performance['metric_comparisons']); table(performance['performance_alerts'])
    if current['labels_available'] and all(current[k] is not None for k in ('true_negatives','false_positives','false_negatives','true_positives')):
        fig=px.imshow([[current['true_negatives'],current['false_positives']],[current['false_negatives'],current['true_positives']]],x=['No churn','Churn'],y=['No churn','Churn'],labels={'x':'Predicted','y':'Actual','color':'Customers'},text_auto=True,color_continuous_scale='Blues')
        st.plotly_chart(fig,key='monitor_confusion',width='stretch')
    st.caption('Performance compares overlapping validation subsets with the full validation cohort. Changes are descriptive, not independent significance tests.')
    st.write('Evidently metrics verified:',performance['evidently_verified_metric_count'])


def render_alerts(alerts):
    frame=pd.DataFrame(alerts)
    statuses=st.multiselect('Alert status',list(COLORS)[:4],default=['WARNING','CRITICAL'],key='monitor_status_filter')
    scenarios=st.multiselect('Alert scenarios',list(SCENARIOS),default=list(SCENARIOS),key='monitor_scenario_filter')
    filtered=frame[frame.status.isin(statuses)&frame.scenario.isin(scenarios)]
    table(filtered)
    st.download_button('Download filtered alerts',filtered.to_csv(index=False).encode(),file_name='monitoring_alerts_filtered.csv',mime='text/csv',key='monitor_alert_download')


def render_downloads(reports):
    name=st.selectbox('Verified report file', ['execution_manifest.json',*sorted(reports.manifest['files'])],key='monitor_report_file')
    data=reports.manifest_bytes if name=='execution_manifest.json' else reports.read_bytes(name)
    reports.check_generation()
    mime={'html':'text/html','json':'application/json','csv':'text/csv'}.get(name.rsplit('.',1)[-1],'application/octet-stream')
    st.download_button('Download selected report',data,file_name=name.rsplit('/',1)[-1],mime=mime,key='monitor_report_download')
    st.caption('Open downloaded Evidently HTML reports locally. HTML is not executed inside this dashboard.')


def render_monitoring_dashboard(model_info):
    st.header('Model Monitoring')
    st.info('Simulated batch monitoring on the original dataset, not live production or temporal drift. No automatic retraining or promotion.')
    st.button('Refresh monitoring reports',key='monitor_refresh')
    try:
        reports=load_monitoring_reports()
        health=reports.read_json('summary/monitoring_health_summary.json')
        alerts=reports.read_json('summary/monitoring_alerts.json')['alerts']
        quality=reports.read_json('data_quality/data_quality_summary.json')
        scenarios={s:reports.scenario(s) for s in SCENARIOS}
        if reports.matches_model(model_info):
            st.success('Verified reports match the active model.')
        else:
            st.warning('Historical reports: active model differs or cannot be verified.')
        st.caption('Monitoring uses the recorded model threshold, not the sidebar override.')
        section=st.radio('Monitoring section',['Overview','Data Quality','Feature Drift','Prediction & Target Drift','Model Performance','Monitoring Alerts','Reports'],horizontal=True,key='monitor_section')
        selected=None
        if section in ('Feature Drift','Prediction & Target Drift','Model Performance'):
            selected=st.selectbox('Monitoring scenario',SCENARIOS,format_func=lambda s:s.replace('_',' ').title(),key='monitor_selected_scenario')
        if section=='Overview': render_overview(reports,health,scenarios)
        elif section=='Data Quality': render_quality(quality)
        elif section=='Feature Drift': render_feature(reports,scenarios,selected)
        elif section=='Prediction & Target Drift': render_prediction(reports,selected,scenarios[selected]['prediction'])
        elif section=='Model Performance': render_performance(scenarios[selected]['performance'])
        elif section=='Monitoring Alerts': render_alerts(alerts)
        else: render_downloads(reports)
        reports.check_generation()
    except (OSError,ValueError,KeyError,TypeError) as error:
        st.error(f'Monitoring reports unavailable or invalid: {error}')
        st.caption('Generate or refresh reports using python -m src.monitoring_pipeline.')
