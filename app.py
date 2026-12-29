"""
app.py — echem-lab Streamlit interface.

Simulate CV, LSV and chronoamperometry for E, EC and EC' mechanisms on planar,
spherical, hemispherical and cylindrical electrodes (1D), compare
against closed-form limits, and fit measured curves to extract D, k0, alpha,
E0, the chemical rate constant and the double-layer capacitance. A second model
kind, surface-confined redox species (echemlab.surface: adsorbed layers and finite
films, no Soft Potato), is simulated and fitted the same way. Every export carries
a JSON provenance manifest. A third kind, a mixed surface–solution model (echemlab.mixed:
a Langmuir layer exchanging with species in solution, on echem-lab's native solver), is
built above the tabs and simulated and fitted the same way (no Series tab yet). Solution
models run on echem-lab's native solver (echemlab.solution), second-order chemistry
included; echem-lab was built on and validated against Soft Potato, which it no
longer runs.

Runs locally only: the server listens on localhost and uploaded data never
leave the machine.

The interface itself lives in app_parts/ (the page in app_parts/page.py, the sidebar, one
module per tab); this file only sets the page up and calls it. Nothing is imported at module
level: a fit pool's spawned workers re-run this file as __mp_main__, and with the page here
each paid Streamlit's and the app's imports (seen on Windows).

Run:  streamlit run app.py
"""

if __name__ == "__main__":  # streamlit runs the script as __main__; a spawned worker does not
    import streamlit as st

    st.set_page_config(page_title="echem-lab", layout="wide")  # first Streamlit call, every run

    from app_parts.page import main

    main()
