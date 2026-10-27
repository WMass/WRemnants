import argparse

from wremnants.postprocessing.postfit_pdf_helper import write_postfit_pdf_file
from wremnants.utilities import theory_utils
from wums import logging, output_tools

parser = argparse.ArgumentParser(
    description="Write the postfit PDF covariance, pulls and member weights of a rabbit "
    "fit result to the file read by postfit-pdf-grids to build LHAPDF grids."
)
parser.add_argument(
    "-f",
    "--fitresult",
    type=str,
    required=True,
    help="Path to the rabbit fit result file.",
)
parser.add_argument(
    "-o", "--output", type=str, required=True, help="Output HDF5 file path."
)
parser.add_argument(
    "-p",
    "--pdf",
    type=str,
    choices=theory_utils.pdfMap.keys(),
    default=None,
    help="PDF set of the fit, if not in the fit result metadata.",
)
parser.add_argument(
    "--pseudoData", type=str, default=None, help="Pseudo-data label to use."
)
parser.add_argument(
    "-v", "--verbose", choices=[0, 1, 2, 3, 4], default=3, help="Set verbosity level."
)
parser.add_argument(
    "--noColorLogger", action="store_true", help="Disable colored logging output."
)
args = parser.parse_args()

logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

meta_info = output_tools.make_meta_info_dict(args=args)
write_postfit_pdf_file(
    args.output,
    args.fitresult,
    pdf=args.pdf,
    result=args.pseudoData,
    command=meta_info.get("command"),
    time=meta_info.get("time"),
    git_hash=meta_info.get("git_hash"),
    git_diff=meta_info.get("git_diff"),
)
logger.info(f"Wrote {args.output}")
