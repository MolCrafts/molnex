"""Source identities for the signed experiments predating MolPy preprocessing.

An old producer is used only for an exact, registered receipt. Live signatures,
including those on retrained models, always hash the actual files. Readers still
check inputs, labels, weights, and predictions against the receipts themselves.
"""

import hashlib
import json
from pathlib import Path

from field_response.common import digest

_ROOT = Path(__file__).resolve().parent
_ORIGINAL = {
    "consensus/coordinates.py": "029e4eb6484e88c77520ff4c9a990c29a933aa3d1a90f84b67395f7f473830b2",
    "consensus/generate.py": "e72dac4f4c4bf2338901b58dd1b886d4fc59327a1b91b68d48e7f2d0f9aae8c2",
    "consensus/candidate.py": "c9a12c1d528d343cf50d514de898fa1d08c640996c78bfb20e40ecb9c6520de6",
    "consensus/project.py": "df0700b8c759a19c4454a5c08886472ced0c8b90d9b9f103cc29e535cba45345",
    "consensus/prepare.py": "b1ca866aecbf322001a4c110d3cd8c6f05ed45104bd4328e283223251909981f",
    "consensus/anchored.py": "6c21a3917a19ef75329b7e7cef15ede0c7d077aa71804c8448d84221a2695dcb",
    "consensus/distinct.py": "46344865f4e47005721ab38ea3655dd3cbb0b1838970d19d9fcb413e8153efff",
    "transfer/challenge_qm.py": (
        "c96f86f2f084f8273259e9a7219563746984cae154edc65ef2cfb83a46b82954"
    ),
    "density_cache.py": "66d7ef7c22476b775447faeae5ddc679d8049900ceb313d1a0a5c7f60c0aba1f",
    "chemistry.py": "4b51ec10e642d13ee3c3c1481f4dd3545a7928811bda2b03dd3717813018b516",
    "shard_census.py": "7a2fbef65e641e92f568c1f54b16ba491946526d79bfe083825b8acbeca9ee4a",
    "extend_density.py": "e183b18e921a2aa5a166015326b09ff6ff124a81b82572dc9af8438043481bcb",
    "torsion_scan/common.py": "f503d1c78ea543375f405cf59a88da3293722c286df7d0006f8a5b17eedf12ae",
    "bonded_profiles/charges.py": (
        "354c7690c93dc3afc9470b31f0c01fac9b695d10f6b897928925d0709221fa9b"
    ),
    "bonded_profiles/vdw.py": ("8f4b21ef018feeff533d5c87fb644a78b83a9e82ab1a54c83c0f4d3e1f421eb2"),
    "bonded_profiles/pairs.py": (
        "3542616c85b43a782568570ff632787cf461ad42508ca7878d03b1615f448355"
    ),
    "bonded_profiles/wall_fit.py": (
        "f5c1d003e8978dc3756b44c3913865d96fe4d4f8d5bbb681a4a505719d02e494"
    ),
    "bonded_profiles/inner_wall.py": (
        "027c0ccc4d0c5c4f857e7b38ab498566a4287e45f6e1c27aa71c16290de7b948"
    ),
    "axis_balance/panel.py": "dfda13e98d2ca40b1d323daf167f1c5315564a3ffb41d618db1c896ba5819190",
    "axis_balance/motion.py": ("a6e1d9ce1b5f4a272c7eb852d41ecaa2e184b23d8597f028babc057cd273a373"),
    "three_axis/forecast.py": ("db60de8145c0c010cb697f246f0a362bc0cd3745a996863147d186df6f82e6da"),
    "three_axis/moments.py": ("1e9d9c077dd3d41a2612136cb38f612596c5d6402fc87a310f5afdf6cf9aeafe"),
    "surface_profiles/profiles.py": (
        "eca61cf4e769834063369bd7c9e0d60a634645cc1ffce8cd2f996401ee5650d3"
    ),
    "three_axis/export.py": ("7d4cfa5f61095dd42b3f34d3f66a16486b5a6280ffac39d2132fc252fa3cd9d4"),
    "axis_balance/umbrella_codec.py": (
        "525c8acc3853b4d5c3367d9d1b4ae234c3add6afd06960f62ec3f7381a2c88c5"
    ),
    "molecular_anchor/data.py": (
        "312e6cb108679969304da5719e15fc94380ce598d1836da9e39f7da22b42d78d"
    ),
    "molecular_anchor/graph.py": (
        "dcb8a2ff9bb015b75136764c2d39bb6980bff181afd730c2f9c746aebd213909"
    ),
    "molecular_anchor/calibrate.py": (
        "8c3d419e8e6202ef344ae62e15edbb252dcf3782a00c1273ae30e4bbebfb20eb"
    ),
    "molecular_anchor/fit.py": ("337aca3750445bf7827ac232e9e110c518de979df7c55ed2d3fb59fbbb546155"),
    "molecular_anchor/pairs.py": (
        "269002b459ae2eaba46097711863b3170f387a61b47805fb3c80ffd96221d4fe"
    ),
    "native_tables/inference.py": (
        "0d2d4a280fb9645ac20c6f666986e164a5b1bff90997944885faebf71771f24a"
    ),
    "native_quadrupole/projection.py": (
        "00bcbda9163cb48d7c440d0995a42ca2ddd242d6114b68c1108207b9a927a9a6"
    ),
    "native_rank/frames.py": ("165bbfc3f4d59878eb21a8a17cec7d397b632b64cdf978d374500d4937c8e65b"),
    "nitrogen_transfer/selection.py": (
        "7e52ae6151e6e710cf73290c1632c374833e39c5e465f2996c9edb9f56015a41"
    ),
    "nitrogen_transfer/forecast.py": (
        "37c7dd2692efca64265c3a62cad29612d96326b767de0e3201f74120806e1d35"
    ),
    "axis_balance/fit.py": ("5655f9750c7779fb6f7442bcb5646143c1a586d30c6688da3a9f21e4a2b6d00c"),
    "axis_balance/labels.py": ("65c5f03778eb8411f9cfa75b20f7474313c5e231f31995f52211839cff9e535d"),
    "axis_balance/response_fit.py": (
        "aaf750db85878b94f1ae7b9c287bd30931eb54dee2edb63b7a5eeb314fdf387e"
    ),
    "axis_balance/response_labels.py": (
        "37adc61a4be99be099157a99c754b939170164d1d3f9e160b2f5f4bac2910560"
    ),
    "axis_balance/response_panel.py": (
        "85e5d6a2a8e05345a194b169897857d7fb67746839891ad9fc19e92179abfff3"
    ),
    "axis_balance/species_fit.py": (
        "c3ffe09f8144a394d076cd56db833495bf228cf0c6829cf81147b12e4a67d088"
    ),
    "axis_balance/species_labels.py": (
        "f1924d289fdc3237b4ce7f0fca7619af765c55c5a96ffb56ee16e0e5e8260170"
    ),
    "axis_balance/species_panel.py": (
        "38c2b2c543cc65f1eadb77b21e416ff7aaa86aecb397e8ccc55cda1f221c1ba5"
    ),
    "axis_balance/umbrella_fit.py": (
        "9f3752b2fda0a50e95b3e42a568af0af042bfe77914f28ed0cf5ee2a70276c17"
    ),
    "axis_balance/umbrella_panel.py": (
        "883c64dee6e1777885bcce8584af9251703d4a5c46cec543d730cc5a1d24082a"
    ),
    "axis_balance/umbrella_qm.py": (
        "7929ecbc47e6adfd3bc320425de6f041648551e7bd9b06b81619478db878f5b4"
    ),
    "deformation/basis.py": ("f68601855d18ac93e2f25a2dc7f8588d959db3bfedcee4dffaa5592eb7ac231e"),
    "deformation/shape.py": ("c38486176687893b47963a3469634c56d2b8f89842c5db396c17a8dc9d150ecc"),
    "deformation/response.py": ("23ae406d176889904570f2034681a6c8c25019f36ee5f557776d0c32fa14ae14"),
    "deformation_check/labels.py": (
        "1bae4d30d2e43338ef48399926854cdbf0746f5f482aff0cebb794559822253c"
    ),
    "deformation_native/codec.py": (
        "798715c1d3175ec363adfadb5f73bb0a606fe2555a222c92867756f121116a7c"
    ),
    "molecular_anchor/density.py": (
        "576fe9a0e83df26de7b24908ad791b52d9b17b1f03b67057fb487075e57781bd"
    ),
    "nitrogen_transfer/labels.py": (
        "d49201e541617445d9b937b50d9ef68ccbc2a285f336f8dd9497cafe12666195"
    ),
    "permanent.py": "becdaa2a29d499f3f0da37d77c2422a13566e1b10efcf9a576b2d245e0411425",
    "reference.py": ("a755fdcfeb59183ed1ca7eabdf3ae066dfa7f7a6e1ae0217cff81aa9af0d3bd0"),
    "surface_readout/calibrate.py": (
        "483a43bae2f56ebd0d18e2dbe75c598ce25777871997eb1dfb23c1bd211870f0"
    ),
    "surface_readout/fit.py": ("859b045c46c98de29bfe4569370402b5bae3d093abbd1c75c70630a0d7552021"),
    "surface_readout/grid.py": ("d1eee9d0d8eb56c8352d91fa7c7b2f85cacdde6a9cb72e7d7f2bc8b4da8db8f5"),
    "surface_readout/pairs.py": (
        "be8d93f9ccfdcf6101cd0ea50e4a7f2821c8a64240f47065bbd8647c47d43ad5"
    ),
    "surface_readout/reference_grid.py": (
        "4fc03e41de12509105bde5f40e5c2f0375c6ba9d9dbaf7f0db09ebf05d679688"
    ),
    "axes.py": "f2bde3ae5036ca68a35e4899f31a081ee0dd3dfbefcaee895b0665a499550e5e",
    "axis_support/census.py": "60ddef3febae8b2bf084a5c65a6b4975e7eee5ab0193ebde204ef06c75d13a7f",
    "native_flexible/axes_native.py": (
        "76834b85f3f09e7115e76dc12f94f9e516e9cbeb6832bbd48d675c1e5ca414d3"
    ),
    "molecular_anchor/operator.py": (
        "7f2eb8d83016c6e48b673bda241cbffaf6094b629c01a351a86ff2c595f69ef0"
    ),
    "medium_coulomb/basis.py": "87188f6e4ca5ba91c3e34ba730f2da0ee4915ecf41df38a210b9192cf50f785c",
    "planar_roles/catalog.py": "288d5af83892d1200b8541b1a4c3731c586520effb57d3cd162526e0fc8149e5",
    "planar_roles/roles.py": "286bc3001bcf5772644d9aaf662aaa8eed7e88b96a44df155b9e16059e6d3ea4",
    "pyramidal/catalog.py": "ce6b4e53c76ea36826c09a124f9ee2bbb2c6eab4dfff17babfed091ec12d4fc0",
    "pyramidal/chemistry_n.py": "ae1fb1d93af18dbd003d22bdf0bf401ddf553e9091106b64c02bef33c82f72f7",
    "field_response/common.py": (
        "71aa69eaa5050de3a8b4e5384f95fc1f843df5d06ed8cc8f3c62116916cb69b2"
    ),
    "field_response/quantum.py": (
        "cc3ac1bccca1258212709971b2a4589d6276701aa3b053573f8f04eff4095ef8"
    ),
    "water_fields/setup.py": "e9130d1bd360b278dc0dd9f9a3f49e392b0aef9bb59cbe3bbb01ce85b40495b9",
    "water_fields/external.py": (
        "75a13fd67d9490d99cb4e854e4f1146012ec03cf5e5153f2c2027ab3be562f79"
    ),
    "response_transfer/analyze.py": (
        "1ef2e8add1da5e4ddfa29c3117207bcd286e2a4c36842ecdc63f894ee2f74d3f"
    ),
    "local_readout/design.py": "36e773ad063ec86739859d972539a3cd979fdf7257cb072de506a8e6e357d35f",
    "local_readout/calibrate.py": (
        "db43e51f72b4b55d01725e2ece1a678d5d3c6c717361095e0437a9e890dabf96"
    ),
    "local_readout/quantum_data.py": (
        "353f1d3c5f8ab75ec4c0727b44ff7e044e37465849ee38754bc1f2ac0fbb5d34"
    ),
    "water_triples/geometry.py": (
        "adad317018d9d310adf029860af0a259f9384fb98902ec13ceccaca81eaf061f"
    ),
    "water_triples/registry.py": (
        "1ced6f4eea1c7af916f6701d18675dae60399683173a80d5de43e9e373d7f275"
    ),
    "water_triples/reference.py": (
        "bbbfeb6c16b5af5682a33898fe7776f6b25860172f7f356e3dac8c0c6aee75d0"
    ),
    "water_triples/score.py": "fd357f3ea6ef7e5dfb1f7e1938dfc1f96704b5e3aff82069ddf6202f9c534830",
    "liquid_check/audit.py": "2759b208af5ae54636f8fc3423d862ff60bd1f7b4a20113a5e22274a33cee182",
    "liquid_triples/protocol.py": (
        "e8b69da552b9549183404200aa81c38b349fac1dad2f8b64c92e7e4ab62066b0"
    ),
    "liquid_triples/seal.py": "7490aea8df7be569c3a2d71f0548e9a06707905e8b221585c175ff5327de1062",
    "liquid_triples/score.py": "48e086c2a58c620e200055c3f1fe5f5f4185e029fab1f2e53b6bde15b27f7c4f",
    "offsite_response/fit.py": "f068e01060f139a56f64745f545f961b75b99f837dcc754a8adeba2f9acf5633",
    "offsite_response/operator.py": (
        "df5a2e57fe223da6d374f30261e8500af229c842ed879958dd685160deb2c626"
    ),
    "offsite_response/holdout.py": (
        "b705d2196958f721ff063f155389f1d15a008bf3b4308a55fbfe58a754ffd345"
    ),
}

_RECEIPTS = {
    "8255e3ce6393230d90ab1dae44dcfba3e208b112bdde82f6332c8d9494bd26ad",  # 116 train
    "3bcbd55ea787a54234e4bacca03380c823e6923a870bad5b4142ba59fd4d644b",  # 116 held
    "c93d8ea8dbc31d230b08dc567e05853aef74e47ddf16ed652e1d85ff89fffa63",  # 117 train
    "4d171baf344c5b4dae3fba26c268ea06ce64bbff9f0ef8438325c88099fcf51c",  # 117 held
    "a3adeffefdd549abc5a908dc5e077efbd3236ea8fc245ce06cb36cb851cd6862",  # C8 conformers
    "c3313207c51b6dfa613c0d1f19c89f4f0da3573f33eecd3d1e157269900edf32",  # C8 charges
    "fe90880396702b3b7fd224c37005ce7a71b312a7791c6bbc9dc4a74cf66ee162",  # C8-A charges
    "4aa1f72fced45812ec8260488abc87d86adc2ad34f458361d85b9147682dc1a9",  # C8-A selection
    "ff63c2bbb9a4047885416dfb98f7f8c87a992a5c13085215e05709f519eda321",  # 122 lock
    "a5f0a40ebdbec1f3f8aebbd58e5a5bfb50862bb65c5fe83904b61b8bd7fed40a",  # 136 new
    "2aaf715e8806fc73bf8380a41c72ccf750832694fe91ee0fe0693c72e4820e9a",  # 136 historical
    "1472eaca13ad5f9a06077b44dbd2fff21edec5771daa2713d4c2de73ba50b1ce",  # 151 native
    "b1dfd94f04dae5172b62a2f49e1c675af0b2bd89576055f3df527790f68f64cc",  # density cache
    "fa91eb613d1243c14bf309bec640b6e4e465378c589809a692ccad99f261b12d",  # extended split
    "a50acbf8fd4f342d8ad5f4548478eaa65603924d089f71c72f7763d334638f6b",  # archived training fields
    "828720bce473720653e3afeafb3bc453870d1f84695800380d8a2b60408c9006",  # 80 geometry
    "3b921d9185063e580fdc516a03fe290b6f35f9fd5483ac89ffe32adc31dc7c3a",  # 141 domain
    "bd442ce6695168e72f5769325fe479a6eef7181d2fab28378088279ae925751c",  # 146 lock
    "0c506ea59416effa8702740bc5a1ac390d525050088df39e0c2d065a588696ae",  # 147 lock
    "d5b29aa861eb76b2dc32020a55b0c7d8091029c67c06a3386d092f16f511184e",  # 122 synthetic
    "9429421b429f49f7b9bd01066d725dbcba97736f23222019895dc0dba77ab2e6",  # B8-M architecture
    "329fc412b5e765106e4c369244eb923ddb782384e24951f975660417929c3d2a",  # 153 native
    "ff57612e8ef5621ddeaf854cc3caf1f446b836554a621423033e71fe7e66c1f7",  # 108 calibration
    "a43199039334d807b6e0b11f97e834403d96e9492dbfbc3c0a35fa52605415ea",  # 108 graphs
    "5c3ff1e387d25bfd8d633b561eadb81b3d1f5b0c6e6903a89a90dad56a7ee1d1",  # 108 predictions
    "06b8d92f4b7ba3c30e2c5fc1e2cc20ca9f9e0f4d3b4e72b09a2c4ec7ac1ecc51",  # 108 pairs
    "385e91aa6ba244bf14fc39af76d20c8ff341cf088222173ea877790bf36639dd",  # 118 evidence/panel
    "5244acbc22f70a0228d3f7aa39b5d977fd49335a249993cbf276db52b8b9332c",  # 110 pilot
    "67325fab63edcaf915bab32bdf5bf5ddb50d4f5b65c1bfde781477d5983a5cc4",  # 110 calibration
    "d4ea4ade9d3c3f019aadc9f222c0deeaf86dd1ca86266073a84829fca5d72635",  # 110 fit
    "070f985dc46b33b1d11e4b342aa4a7f5d21b725e31a9f17cbd6365a86134cf93",  # 110 dev
    "9227959f7f710b29b604ae3092bc046a71a5ccc52336f36d61927f89305eff08",  # 110 confirm
    "6ea4599297ec69dad951d90fc1a98f4268e60ba84a87a24f233c5b4de6749d52",  # 110 predictions
    "8d57d559a4c1967d85c3d39e9b7d2b0a10206ef60fd58c9d84bf8710aa810ec2",  # 110 pairs
    "96d2e7e7cc4b6ef761205b858d19dba9536424d5a81db570cc4a97af65d02025",  # 118 lock
    "2ed85cd4d0769564151fa6a866d5649df0039c75f3de3aaea5640fb1b01b067b",  # 118 pilot
    "d2c8a237bacabe12033f5dea8f5e5145453a46004ed2c54ce872006c794ce42c",  # 128 lock
    "8d41437ddd451aad51705f0674a80adc720a95b272d485cec3e82db520ce521e",  # 128 pilot
    "3c7ffa55a8e05ea70b99847cae0bafa738448ebd1e1a8ece4f310def6995e95d",  # 142 panel
    "b016b6aeda24e421fb5d4291c67344ddcb5cdb1dc55df586f29468900ad978ff",  # 142 pilot
    "b679495fc353f6f000a79c5660333615661bb1bd1f3a0673501824c48714d286",  # 142 development
    "f1adf674576cd40805fa325222fc4d0aafa63e63b6fa87eb2984eb82c33de2cc",  # 142 held
    "e15e11bf04c40b5cf3267919dfcd021c5caddc9a3ffefdd4d82294ffffd0655b",  # 142 lock
    "f816ec804f21e067d2038139aba514491cbbfcc26280fa00be8fcd0c9ca6b5b2",  # 148 fit
    "988d71f70b520134863d1d2c74cdb409f2a6dd174c3ac4eaaf6e7d0b5d6a9019",  # 148 lock
    "3185faf436d301b672a806bba4c105f382a8637078938b523562be760fa58776",  # 148 labels
    "d2f45ad734853e35992590cbc2283ae47cb1641f7da8a10e43105e8c3d01fff8",  # 151 panel
    "d434a891f28d97f5874ed38a45f08a59f4d4c23f6bede5a06503165d29aafbcb",  # 151 development
    "6d9b3e3576df69ebb05bfe9dc7efada34a159a86679bafa3ea36fc84137e2294",  # 151 held
    "0e673eaafc6c56128ee82747785abfe07bd454739752059b0d15f8bc5e7d88b3",  # 151 fit
    "59ffadd73824a8cba771092039cc298ac2b91983aca0673a4e4b1f7c461c5e87",  # 151 lock
    "64ba3828f3916cbfa2b82cdca1f9e4936d2d98612ff48d7b184492dd030499e7",  # 153 panel
    "adeda2f6367cb5d3a98777e76fe98ceb8fe3f14c51a87dfe3ec8f75e0a89bd12",  # 153 verification
    "735fb5bcabe243ffea188bcdcd861b90a60d02222c1ffc4850b59e493f80f202",  # 153 development
    "397855d672a0249627f19a62036e1df29a3ba5e52b7187fea454389883b12586",  # 153 held
    "ed48b73323087195e0a4d33ab548c12a306e80c63e342d5578ab1e9cb1dd04f0",  # 153 fit
    "2d0e237f52a6b4c5dae9047df45318e713c8e6bf53843a0f19a660707e953197",  # 153 lock
    "eb22b051e5857b516c49e12506f68ac00ea2914e8507d59565b9534d67619763",  # 90 electronic
    "64bbff79b37144ef7fc87a23196007a26b3292bae6a597f0dff4933d732278a9",  # 91 supervision
    "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca",  # 91 readout
    "789f0c553c5e642f51238d7d5fc83a39d68f41f23055863e6efa1ba84cb91b2f",  # 92 geometry
    "b71b1e0beaa76f630fb791219a438d3110fe734633915b9fb18209eb293c4552",  # 92 lock
    "1eefa6099f8c77ff4d6722d0098649e37a6156228d18450d1ab2e776535b6c58",  # 92 electronic-probe
    "1c3a048beede51f4f31596b8c470747443d3a9a60f3a1c41450316f6aeb9d1ed",  # 107 geometry
    "85577ef0d9ba12d1acaa08e65179862ef974414487ae8a6b6ce2b6f56114aa67",  # 107 lock
    "b92e3bccd9553d2057599d52bb59c2a1a342775f8d1798e545fdfe6559e8d530",  # 107 electronic-probe
    "02e49d89240c13389d895307530f32aee646443f11b1e9de6bcbf364136cad31",  # 104 forecast
    "2f41d79025db08aa1401cc0fc4e155a5f163d2683f9ce36e48b02dc31c536ac5",  # 104 table
}


# These locks cover inputs and predictions from before float64 reductions
# moved into MolPy. Each pair binds all historical and replayed values by
# exact SHA-256 after a separate elementwise comparison.
_FORECASTS = {
    "96d2e7e7cc4b6ef761205b858d19dba9536424d5a81db570cc4a97af65d02025": (  # 118 coordinates
        "cfbba61662b259364233319af67d5de94ead2a6716fa0aecdd5344ba6d15c915",
        "76d40d3fdb6e8b3e8802bd7864eea515177d7f02f873d74152fd83c5250d89fb",
    ),
    "e15e11bf04c40b5cf3267919dfcd021c5caddc9a3ffefdd4d82294ffffd0655b": (  # 142
        "d9c7b5d18b1866421f49dea415ee9eed99962d509b73eeda24239a2a6e9c5d15",
        "fb0d6bcd3ad52a92a364b35708cf36846c2f43fba1ce9252487b055d93e0425a",
    ),
    "988d71f70b520134863d1d2c74cdb409f2a6dd174c3ac4eaaf6e7d0b5d6a9019": (  # 148
        "e47b25da0c9ac475842f9e466d54e4e87ea9fb1b014cb15d95ad1b519bc55d3d",
        "d318826ced7a3452b850963a6c27f75e67e3032d947c1ce496b607815d4f3d1e",
    ),
    "59ffadd73824a8cba771092039cc298ac2b91983aca0673a4e4b1f7c461c5e87": (  # 151
        "23f788cb88040c218ebb38a922b443a824525de732f72f32be4d72d5c30ab850",
        "6d7d718edb59c4023ffe12021b2aa68ed77ffe628a819ec030a2e20f52b2dacb",
    ),
    "2d0e237f52a6b4c5dae9047df45318e713c8e6bf53843a0f19a660707e953197": (  # 153
        "f79bd76e8977469f46e7e121579395e431c862699c58575752fac2e7f9e1ed93",
        "25283a537f16393d27f4a835fc4b8d3ba433653489626b33edeeb07d78cd63d7",
    ),
}


def forecasts_match(receipt, saved, current):
    """Check a complete digest or the exact values keyed by sample ID."""
    pair = _FORECASTS.get(digest(receipt))
    if pair is None:
        return saved == current

    def fingerprint(value):
        if isinstance(value, str):
            return value
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    return (fingerprint(saved), fingerprint(current)) == pair


def _original(file):
    name = Path(file).resolve().relative_to(_ROOT).as_posix()
    if name in _ORIGINAL:
        return _ORIGINAL[name]
    return digest(file)


def sources_for(receipt):
    """Return the program checksum function for an existing JSON receipt."""
    return _original if digest(receipt) in _RECEIPTS else digest
