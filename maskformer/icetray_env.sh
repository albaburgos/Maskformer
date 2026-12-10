# icetray for the extraction scripts (cvmfs py3-v4.3.0, icetray v1.11.1), with pyarrow for its python from a local folder.
#   source icetray_env.sh; $ICETRAY_SHELL python extract.py ...
export ICETRAY_SHELL=/cvmfs/icecube.opensciencegrid.org/py3-v4.3.0/RHEL_7_x86_64/metaprojects/icetray/v1.11.1/env-shell.sh
export PYTHONPATH=/n/home02/aburgosmondejar/IceCube/Antikt/coinc_siren/pydeps:${PYTHONPATH:-}
