"""Shared presentation and read-only artifact access."""
from pathlib import Path
from html import escape
import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
GREEN, ORANGE = '#17634b', '#ca623c'
COLORS = [GREEN, ORANGE, '#79958b', '#c6ab65', '#526c8c']

@st.cache_data(show_spinner=False)
def read_table(path):
    full = ROOT / path
    return pd.read_parquet(full) if full.suffix == '.parquet' else pd.read_csv(full).rename(columns={'Unnamed: 0': 'field'})

def table(path):
    try:
        return read_table(path).copy()
    except (FileNotFoundError, OSError, ValueError, ImportError) as exc:
        st.warning(f'Artifact unavailable: {path}. Generate the report to enable this section. ({type(exc).__name__})')
        return pd.DataFrame()

@st.cache_resource(show_spinner='Loading local model…')
def model(path):
    return joblib.load(ROOT / path)

def setup():
    st.markdown(f'<style>{(Path(__file__).parent / "style.css").read_text()}</style>', unsafe_allow_html=True)
    alt.data_transformers.disable_max_rows()

def header(number, title, subtitle, scope):
    st.markdown(f'<div class="eyebrow">GROWTH INTELLIGENCE / {escape(number)}</div><h1>{escape(title)}</h1><p class="intro">{escape(subtitle)}</p><div class="scope">{escape(scope)}</div>', unsafe_allow_html=True)

def section(title, subtitle=None):
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)

def note(title, body):
    st.markdown(f'<div class="insight"><span>{escape(title)}</span><p>{escape(body)}</p></div>', unsafe_allow_html=True)

def metrics(items):
    group_key='metrics-'+items[0][0].lower().replace(' ','-')
    with st.container(key=group_key):
        for col, item in zip(st.columns(len(items)), items):
            with col:
                st.metric(item[0], item[1], help=item[2] if len(item) > 2 else None)

def chart(spec, height=290):
    st.altair_chart(spec.properties(height=height).configure_view(stroke=None).configure_axis(labelColor='#53635a', titleColor='#53635a', gridColor='#e6e9e1', domain=False, tickSize=0, labelPadding=9, titlePadding=12).configure_legend(title=None, labelColor='#35483d').configure(background='#fbfcf8'), width='stretch')

def bars(df, category, value, title=None, percent=False, color=GREEN):
    chart(alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=3, size=22).encode(y=alt.Y(f'{category}:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)), x=alt.X(f'{value}:Q', title=title or value.replace('_', ' ').title(), axis=alt.Axis(format='.0%' if percent else '~s')), tooltip=[alt.Tooltip(f'{category}:N'), alt.Tooltip(f'{value}:Q', format='.2%' if percent else ',.3f')]))

def download(df, name, label='Download data'):
    st.download_button(label, df.to_csv(index=False).encode('utf-8'), file_name=name, mime='text/csv', key=name)

def details(df, name):
    with st.expander('Explore the underlying data'):
        st.dataframe(df, hide_index=True, width='stretch')
        download(df, name)
