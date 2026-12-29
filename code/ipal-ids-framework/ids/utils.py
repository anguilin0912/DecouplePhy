from .DecouplePhy.DecouplePhy import DecouplePhy
from .Knowledgebased.ExpertInvariants import ExpertInvariants
from .LSTMAEOCSVM.LSTMAEOCSVM import LSTMAEOCSVM
from .PCGAT.PCGAT import PCGAT
from .ITransformer.ITransformer import ITransformer
from .GDN.GDN import GDNMeta
from .InvariantRules.InvariantRules import InvariantRules
from .GMMLime.GMMLime import GMMLime

idss = [
    DecouplePhy,
    ExpertInvariants,
    LSTMAEOCSVM,
    PCGAT,
    ITransformer,
    GDNMeta,
    InvariantRules,
    GMMLime,
]

def get_all_iidss():
    return {ids._name: ids for ids in idss}
